import base64
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
from lxml import etree

from fibrillate.preprocessing.utils import (
    fill_nan_linear,
    remove_baseline_wander,
    resample_ecg,
)

ORDERED_LEADNAMES: List[str] = [
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
]

RACE_CODE_MAP: Dict[str, str] = {
    "2106-3": "White",
    "2131-1": "Other",
    "2076-8": "Native Hawaiian or Other Pacific Islander",
    "2054-5": "Black or African American",
    "2028-9": "Asian",
    "1002-5": "American Indian or Alaska Native",
}

# measurement tag maps per manufacturer
MEASUREMENT_MUSE_MAP: Dict[str, str] = {
    "HR": "VentricularRate",
    "PR": "PRInterval",
    "P_axis": "PAxis",
    "QRS": "QRSDuration",
    "QRS_axis": "RAxis",
    "T_axis": "TAxis",
    "QT": "QTInterval",
    "QTc": "QTCorrected",
    "QRS_onset": "QOnset",
}
MEASUREMENT_CARDIOLEX_MAP: Dict[str, str] = {
    "HR": "HeartRate",
    "PR": "OverallPRInterval",
    "P_axis": "PFrontalAxis",
    "QRS": "OverallQrsDuration",
    "QRS_axis": "QrsFrontalAxis",
    "T_axis": "TFrontalAxis",
    "QT": "OverallQTInterval",
    "QTc": "QTc",
    "QRS_onset": "OverallQrsOnset",
}
MEASUREMENT_HL7_MAP: Dict[str, str] = {
    "HR": "MDC_ECG_TIME_PD_RR",
    "PR": "MDC_ECG_TIME_PD_PR",
    "P": "MDC_ECG_TIME_PD_P",
    "P_axis": "MDC_ECG_ANGLE_P_FRONT",
    "QRS": "MDC_ECG_TIME_PD_QRS",
    "QRS_axis": "MDC_ECG_ANGLE_QRS_FRONT",
    "T_axis": "MDC_ECG_ANGLE_T_FRONT",
    "QT": "MDC_ECG_TIME_PD_QT",
    "QTc": "MDC_ECG_TIME_PD_QTc",
}
MEASUREMENT_LIFEPAK_MAP: Dict[str, str] = {
    "HR": "12LeadHeartRate",
    "PR": "12LeadPR",
    "P_axis": "12LeadPAxis",
    "QRS": "12LeadQRS",
    "QRS_axis": "12LeadQRSAxis",
    "T_axis": "12LeadTAxis",
    "QT": "12LeadQT",
    "QTc": "12LeadQTc",
    "QRS_onset": "12LeadQRSOnset",
}


# multiply by these to convert to millivolts / seconds respectively.
_VOLTAGE_SCALES: Dict[str, float] = {
    "nv": 1e-6,
    "uv": 1e-3,
    "microvolts": 1e-3,
    "mv": 1.0,
    "v": 1e3,
}
_TIME_SCALES: Dict[str, float] = {
    "ns": 1e-9,
    "us": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
}


def _lookup_scale(unit: str, table: Dict[str, float]) -> float:
    key = unit.lower()
    if key not in table:
        raise ValueError(f"Unrecognised unit: '{unit}'")
    return table[key]


def convert_to_mv(value: Union[int, float, str], unit: str) -> float:
    """Convert a voltage value to millivolts."""
    return float(value) * _lookup_scale(unit, _VOLTAGE_SCALES)


def convert_to_hz(value: Union[int, float, str], unit: str) -> float:
    """Convert a sampling period to Hertz (1 / period_in_seconds)."""
    return 1.0 / (float(value) * _lookup_scale(unit, _TIME_SCALES))


def _stack_leads(
    data: Dict[str, np.ndarray],
    sampling_rate: int,
    output_sampling_rate: int = 500,
) -> np.ndarray:
    """Derive any missing augmented leads, stack into a (12, T) array, and apply resampling + baseline wander removal.

    Parameters
    ----------
    data : dict
        Lead name → 1-D array in millivolts.  At minimum "I" and "II"
        must be present; "III", "aVR", "aVL", "aVF" are
        derived from them when absent.
    sampling_rate : int
        Native sampling rate of the input arrays (Hz).
    output_sampling_rate : int
        Target sampling rate (Hz, default 500).

    Returns
    -------
    np.ndarray of shape (12, T_out)
    """
    if data.get("III") is None:
        data["III"] = data["II"] - data["I"]
    if data.get("aVR") is None:
        data["aVR"] = -(data["I"] + data["II"]) / 2
    if data.get("aVL") is None:
        data["aVL"] = (data["I"] - data["III"]) / 2
    if data.get("aVF") is None:
        data["aVF"] = (data["II"] + data["III"]) / 2

    x = np.stack([data[lead] for lead in ORDERED_LEADNAMES])
    x = fill_nan_linear(x)
    if sampling_rate != output_sampling_rate:
        x = resample_ecg(x, sampling_rate, output_sampling_rate)
    return remove_baseline_wander(x, output_sampling_rate)


def _parse_hl7_lead_data(
    elements: List[etree._Element],
) -> Dict[str, np.ndarray]:
    """Decode HL7 lead elements into a lead-name → array dict (mV)."""
    data = {}
    for element in elements:
        leadname = element.get("code").split("MDC_ECG_LEAD_", 1)[1]
        origin_el = element.find("../value/origin")
        origin = convert_to_mv(origin_el.get("value"), origin_el.get("unit"))
        scale_el = element.find("../value/scale")
        scale = convert_to_mv(scale_el.get("value"), scale_el.get("unit"))
        samples = np.fromstring(element.findtext("../value/digits"), sep=" ")
        data[leadname] = origin + scale * samples
    return data


def get_machine_measurements_hl7(
    tree: etree._ElementTree,
) -> Dict[str, Optional[int]]:
    """Extract machine measurements from an HL7 aECG tree."""
    annotation_sets = tree.xpath(
        './/series[code/@code="RHYTHM"]/derivation/derivedSeries/subjectOf/annotationSet'
    )
    if not annotation_sets:
        return {}
    annotation_set = annotation_sets[0]
    measurements: Dict[str, Optional[int]] = {}
    for name, code in MEASUREMENT_HL7_MAP.items():
        if name == "HR":
            el = tree.xpath(".//annotation[code/@code='MDC_ECG_TIME_PD_RR']/value")
            measurements["HR"] = int(60000 / int(el[0].get("value"))) if el else None
        else:
            el = annotation_set.xpath(f".//annotation[code/@code='{code}']/value")
            measurements[name] = int(el[0].get("value")) if el else None
    return measurements


def get_interpretation_hl7(tree: etree._ElementTree) -> Optional[str]:
    """Extract the ECG interpretation text from an HL7 aECG tree."""
    element = tree.xpath(".//annotation[code/@code='MDC_ECG_INTERPRETATION']/value")
    if element:
        return "\n".join(element[0].text.strip().split("\n"))
    return None


def get_demographic_metadata_hl7(
    tree: etree._ElementTree,
) -> Dict[str, Any]:
    """Extract patient and study demographics from an HL7 aECG tree."""
    demographics = tree.findall(".//subjectDemographicPerson")
    if len(demographics) != 1:
        raise ValueError("Expected exactly one subjectDemographicPerson element")
    demographics = demographics[0]

    study_dt = datetime.strptime(
        tree.find("effectiveTime/low").get("value"), "%Y%m%d%H%M%S"
    )
    birth_year = datetime.strptime(
        demographics.find("birthTime").get("value"), "%Y%m%d"
    )
    race_code = demographics.find("raceCode").get("code")
    return {
        "patient_id": tree.find(".//trialSubject/id").get("extension"),
        "study_id": tree.find("id").get("root"),
        "study_dt": str(study_dt),
        "age": int((study_dt - birth_year).days // 365),
        "sex": demographics.find("administrativeGenderCode").get("displayName"),
        "race": RACE_CODE_MAP.get(race_code, race_code),
        "interpretation": get_interpretation_hl7(tree),
        "measurements": get_machine_measurements_hl7(tree),
        "device": (
            tree.findtext(".//manufacturerOrganization/name")
            + " "
            + tree.findtext(".//manufacturerModelName")
        ),
        "filename": tree.docinfo.URL.split("/")[-1],
    }


def parse_ecg_hl7(
    tree: etree._ElementTree,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], int, Dict[str, Any]]:
    """Parse a GE/Philips HL7 aECG XML tree.

    Parameters
    ----------
    tree : lxml ElementTree

    Returns
    -------
    tuple of (rhythm_data, median_data, sampling_rate, metadata)
    """
    rhythm_matches = tree.xpath('//series[code/@code="RHYTHM"]/component')
    if len(rhythm_matches) != 1:
        raise ValueError("Expected exactly one RHYTHM series")
    rhythm_waveform = rhythm_matches[0]

    increments = rhythm_waveform.xpath(
        './/value[starts-with(@*[local-name()="type"],"GLIST_")]/increment'
    )
    increment_values = list({inc.get("value") for inc in increments})
    sampling_rate = int(
        convert_to_hz(float(increment_values[0]), increments[0].get("unit"))
    )

    rhythm_elements = rhythm_waveform.xpath(
        './/code[starts-with(@code,"MDC_ECG_LEAD_")]'
    )
    rhythm_data = _parse_hl7_lead_data(rhythm_elements)

    median_matches = tree.xpath(
        '//derivedSeries[code/@code="REPRESENTATIVE_BEAT"]/component'
    )
    if len(median_matches) != 1:
        raise ValueError("Expected exactly one REPRESENTATIVE_BEAT series")
    median_elements = median_matches[0].xpath(
        './/code[starts-with(@code,"MDC_ECG_LEAD_")]'
    )
    median_data = _parse_hl7_lead_data(median_elements)

    return rhythm_data, median_data, sampling_rate, get_demographic_metadata_hl7(tree)


def _parse_muse_lead_data(
    elements: List[etree._Element],
) -> Dict[str, np.ndarray]:
    """Decode MUSE LeadData elements into a lead-name → array dict (mV)."""
    data = {}
    for element in elements:
        leadname = element.findtext("LeadID")
        scale = convert_to_mv(float(element.findtext("LeadAmplitudeUnitsPerBit")), "uv")
        raw = base64.b64decode(element.find("WaveFormData").text)
        data[leadname] = np.frombuffer(raw, dtype=np.int16) * scale
    return data


def get_interpretation_muse(
    tree: etree._ElementTree,
    tag: str = "Diagnosis",
) -> Optional[str]:
    """Extract machine interpretation text from a MUSE tree."""
    diagnosis = tree.find(f".//{tag}")
    if diagnosis is None:
        return None
    lines, statement = [], []
    for el in diagnosis.findall("DiagnosisStatement"):
        flag = el.find("StmtFlag")
        statement.append(el.find("StmtText").text.strip())
        if flag is not None and flag.text == "ENDSLINE":
            lines.append(" ".join(statement))
            statement = []
    if statement:
        lines.append(" ".join(statement))
    return "\n".join(lines)


def get_machine_measurements_muse(
    tree: etree._ElementTree,
) -> Optional[Dict[str, Optional[int]]]:
    """Extract machine measurements from a MUSE tree."""
    element = tree.find("RestingECGMeasurements")
    if element is None:
        return None
    measurements: Dict[str, Optional[int]] = {}
    for name, tag in MEASUREMENT_MUSE_MAP.items():
        el = element.find(tag)
        measurements[name] = int(el.text) if el is not None else None
    p_onset = element.find("POnset")
    p_offset = element.find("POffset")
    if p_onset is not None and p_offset is not None:
        measurements["P"] = int(p_offset.text) - int(p_onset.text)
    return measurements


def get_demographic_metadata_muse(
    tree: etree._ElementTree,
) -> Dict[str, Any]:
    """Extract patient and study demographics from a MUSE tree."""
    patient = tree.findall(".//PatientDemographics")
    if len(patient) != 1:
        raise ValueError("Expected exactly one PatientDemographics element")
    patient = patient[0]

    test = tree.findall(".//TestDemographics")
    if len(test) != 1:
        raise ValueError("Expected exactly one TestDemographics element")
    test = test[0]

    return {
        "patient_id": patient.findtext("PatientID"),
        "study_id": tree.docinfo.URL.split("/")[-1].split(".xml")[0],
        "study_dt": f"{test.findtext('AcquisitionDate')} {test.findtext('AcquisitionTime')}",
        "age": int(patient.findtext("PatientAge")),
        "sex": patient.findtext("Gender"),
        "race": patient.findtext("Race"),
        "interpretation": get_interpretation_muse(tree, tag="Diagnosis"),
        "machine_interpretation": get_interpretation_muse(
            tree, tag="OriginalDiagnosis"
        ),
        "measurements": get_machine_measurements_muse(tree),
        "device": "GE MUSE " + test.findtext("AcquisitionDevice", "UNDEFINED"),
        "filename": tree.docinfo.URL.split("/")[-1],
    }


def parse_ecg_muse(
    tree: etree._ElementTree,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], int, Dict[str, Any]]:
    """Parse a GE MUSE XML tree.

    Parameters
    ----------
    tree : lxml ElementTree

    Returns
    -------
    tuple of (rhythm_data, median_data, sampling_rate, metadata)
    """
    rhythm_matches = tree.findall(".//Waveform/[WaveformType='Rhythm']")
    if len(rhythm_matches) != 1:
        raise ValueError("Expected exactly one Rhythm waveform")
    rhythm_waveform = rhythm_matches[0]
    sampling_rate = int(rhythm_waveform.find("SampleBase").text)
    rhythm_data = _parse_muse_lead_data(rhythm_waveform.findall(".//LeadData"))

    median_matches = tree.findall(".//Waveform/[WaveformType='Median']")
    if len(median_matches) != 1:
        raise ValueError("Expected exactly one Median waveform")
    median_data = _parse_muse_lead_data(median_matches[0].findall(".//LeadData"))

    return rhythm_data, median_data, sampling_rate, get_demographic_metadata_muse(tree)


_CARDIOLEX_NS = {"": "http://cardiolex.se/RestEcg.xsd"}


def _parse_cardiolex_lead_data(
    elements: List[etree._Element],
    namespaces: Dict[str, str],
) -> Dict[str, np.ndarray]:
    """Decode Cardiolex lead elements into a lead-name → array dict (mV)."""
    data = {}
    for element in elements:
        leadname = element.findtext("LeadId", namespaces=namespaces)
        scale = convert_to_mv(
            float(element.findtext("Resolution", namespaces=namespaces)), "uv"
        )
        raw = base64.b64decode(element.find("Samples", namespaces=namespaces).text)
        data[leadname] = np.frombuffer(raw, dtype=np.int16) * scale
    return data


def get_interpretation_cardiolex(
    tree: etree._ElementTree,
    namespaces: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Extract interpretation text from a Cardiolex tree."""
    ns = namespaces or _CARDIOLEX_NS
    elements = tree.findall(".//Statements/Statement/Text", namespaces=ns)
    lines = []
    for el in elements:
        if el.text:
            lines.append(
                el.text.replace("&amp;", "&").replace("&gt;", ">").replace("&lt;", "<")
            )
    return "\n".join(lines) if lines else None


def get_machine_measurements_cardiolex(
    tree: etree._ElementTree,
    namespaces: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Optional[int]]]:
    """Extract machine measurements from a Cardiolex tree."""
    ns = namespaces or _CARDIOLEX_NS
    element = tree.find(".//Measurements", namespaces=ns)
    if element is None:
        return None
    measurements: Dict[str, Optional[int]] = {}
    for name, tag in MEASUREMENT_CARDIOLEX_MAP.items():
        el = element.find(tag, namespaces=ns)
        measurements[name] = int(el.text) if el is not None else None
    p_onset = element.find("OverallPOnset", namespaces=ns)
    p_term = element.find("OverallPTermination", namespaces=ns)
    if p_onset is not None and p_term is not None:
        measurements["P"] = int(p_term.text) - int(p_onset.text)
    return measurements


def get_demographic_metadata_cardiolex(
    tree: etree._ElementTree,
    namespaces: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Extract patient and study demographics from a Cardiolex tree."""
    ns = namespaces or _CARDIOLEX_NS
    patient = tree.findall(".//Patient", namespaces=ns)
    if len(patient) != 1:
        raise ValueError("Expected exactly one Patient element")
    patient = patient[0]

    examination = tree.findall(".//Examination", namespaces=ns)
    if len(examination) != 1:
        raise ValueError("Expected exactly one Examination element")
    examination = examination[0]

    device_type = examination.findtext("Equipment/Type", namespaces=ns) or ""
    device_version = examination.findtext("Equipment/Version", namespaces=ns) or ""
    return {
        "patient_id": patient.findtext("Id", namespaces=ns),
        "study_id": examination.findtext("ExamId", namespaces=ns),
        "study_dt": examination.findtext("ExamDateTime", namespaces=ns),
        "age": int(patient.findtext("BirthDate", namespaces=ns).split()[0]),
        "sex": patient.findtext("Sex", namespaces=ns),
        "race": patient.findtext("Race", namespaces=ns),
        "interpretation": get_interpretation_cardiolex(tree, namespaces=ns),
        "measurements": get_machine_measurements_cardiolex(tree, namespaces=ns),
        "device": f"Cardiolex {device_type} {device_version}".strip(),
        "filename": tree.docinfo.URL.split("/")[-1],
    }


def parse_ecg_cardiolex(
    tree: etree._ElementTree,
    namespaces: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], int, Dict[str, Any]]:
    """Parse a Cardiolex XML tree.

    Parameters
    ----------
    tree : lxml ElementTree
    namespaces : dict, optional
        XML namespace map (defaults to the Cardiolex standard namespace).

    Returns
    -------
    tuple of (rhythm_data, median_data, sampling_rate, metadata)
    """
    ns = namespaces or _CARDIOLEX_NS

    rhythm_matches = tree.findall("Leads", namespaces=ns)
    if len(rhythm_matches) != 1:
        raise ValueError("Expected exactly one Leads element")
    rhythm_waveform = rhythm_matches[0]
    sampling_rate = int(rhythm_waveform.find(".//SampleRate", namespaces=ns).text)
    rhythm_data = _parse_cardiolex_lead_data(
        rhythm_waveform.findall("RhythmLead", namespaces=ns), ns
    )

    median_matches = tree.findall("Beats", namespaces=ns)
    if len(median_matches) != 1:
        raise ValueError("Expected exactly one Beats element")
    median_data = _parse_cardiolex_lead_data(
        median_matches[0].findall("ComplexLead", namespaces=ns), ns
    )

    return (
        rhythm_data,
        median_data,
        sampling_rate,
        get_demographic_metadata_cardiolex(tree, ns),
    )


def _get_lifepak_waveform_tree(
    tree: etree._ElementTree,
) -> etree._ElementTree:
    """Locate and parse the companion Lifepak waveform XML file."""
    record_dir = Path(*Path(tree.docinfo.URL).parts[:-1])
    waveform_element = tree.find(".//AdditionalFiles/Waveform")
    if waveform_element is not None:
        candidate = record_dir / waveform_element.text.split("\\")[-1]
        for path in [str(candidate), tree.docinfo.URL.replace(".xml", "_Waveform.xml")]:
            try:
                return etree.parse(path)
            except Exception:
                continue
    raise ValueError(f"Could not locate waveform file for {tree.docinfo.URL}")


def _parse_lifepak_lead_element(element: etree._Element) -> np.ndarray:
    """Decode a single Lifepak RecordData element to a mV array."""
    samples = np.fromstring(
        element.findtext("Waveforms/YValues/RealValue/Data"), sep=","
    )
    origin = convert_to_mv(
        element.findtext("Waveforms/XValues/StartSample"),
        element.find("Waveforms/YValues").get("unit"),
    )
    scale = convert_to_mv(element.findtext("Waveforms/YValues/RealValue/Scale"), "mv")
    return scale * samples + origin


def get_interpretation_lifepak(tree: etree._ElementTree) -> Optional[str]:
    """Extract interpretation text from a Lifepak tree."""
    lines = [
        el.text for el in tree.findall(".//Interpretations/Interpretation") if el.text
    ]
    return "\n".join(lines) if lines else None


def get_machine_measurements_lifepak(
    tree: etree._ElementTree,
) -> Dict[str, Optional[int]]:
    """Extract machine measurements from a Lifepak tree."""
    element = tree.find(".//Events/Event[@Type='12Lead']/Values")
    measurements: Dict[str, Optional[int]] = {}
    for name, value in MEASUREMENT_LIFEPAK_MAP.items():
        el = element.find(f"Value[@Type='{value}']")
        measurements[name] = int(el.text) if el is not None else None
    p_onset = element.find("Value[@Type='12LeadPOnset']")
    p_offset = element.find("Value[@Type='12LeadPOffset']")
    if p_onset is not None and p_offset is not None:
        measurements["P"] = int(p_offset.text) - int(p_onset.text)
    return measurements


def get_demographic_metadata_lifepak(
    tree: etree._ElementTree,
) -> Dict[str, Any]:
    """Extract patient and study demographics from a Lifepak tree."""
    patient = tree.find(".//Patient")
    if patient is None:
        raise ValueError("Expected a Patient element")

    waveform_tree = _get_lifepak_waveform_tree(tree)
    record_devices = waveform_tree.findall(".//RecordingDevice")
    if len(record_devices) != 1:
        raise ValueError("Expected exactly one RecordingDevice element")
    record_device = record_devices[0]

    study_dt_el = tree.find(".//Events/Event[@Type='12Lead']/DateTime")
    study_dt = datetime.strptime(study_dt_el.text, "%Y-%m-%dT%H:%M:%S.%f")
    return {
        "patient_id": patient.findtext("PatientID"),
        "study_id": waveform_tree.getroot().get("studyID"),
        "study_dt": str(study_dt),
        "age": int(patient.findtext("Age")),
        "sex": patient.findtext("Sex"),
        "race": patient.findtext("Race"),
        "interpretation": get_interpretation_lifepak(tree),
        "measurements": get_machine_measurements_lifepak(tree),
        "device": (
            record_device.findtext("Manufacturer")
            + " - "
            + record_device.findtext("Model")
        ),
        "filename": tree.docinfo.URL.split("/")[-1],
    }


def parse_ecg_lifepak(
    tree: etree._ElementTree,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], int, Dict[str, Any]]:
    """Parse a Lifepak XML tree (waveforms are in a companion file).

    Parameters
    ----------
    tree : lxml ElementTree

    Returns
    -------
    tuple of (rhythm_data, median_data, sampling_rate, metadata)
    """
    waveform_tree = _get_lifepak_waveform_tree(tree)
    sampling_rate = int(
        waveform_tree.findtext(".//RecordData/Waveforms/XValues/SampleRate")
    )

    rhythm_data: Dict[str, np.ndarray] = {}
    median_data: Dict[str, np.ndarray] = {}
    for element in waveform_tree.xpath(".//RecordData"):
        leadname = element.findtext("Channel")
        if leadname.startswith("Median "):
            median_data[leadname.split("Median ")[-1]] = _parse_lifepak_lead_element(
                element
            )
        elif leadname in ORDERED_LEADNAMES:
            rhythm_data[leadname] = _parse_lifepak_lead_element(element)

    return (
        rhythm_data,
        median_data,
        sampling_rate,
        get_demographic_metadata_lifepak(tree),
    )


def get_machine_measurements_zoll(
    record: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Extract machine measurements from a ZOLL JSON record."""
    analysis = record.get("AnalysisResult")
    if analysis is None:
        return None
    return {
        "HR": analysis["HeartRate"],
        "PR": analysis["PrInt"],
        "P_axis": analysis["PAxis"],
        "QRS": analysis["QrsDur"],
        "QRS_axis": analysis["QrsAxis"],
        "T_axis": analysis["TAxis"],
        "QT": analysis["QtInt"],
        "QTc": analysis["CorrQtInt"],
    }


def get_demographic_metadata_zoll(
    record: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract patient and study demographics from a ZOLL JSON record."""
    analysis = record.get("AnalysisResult")
    interpretation = (
        "\n".join(analysis["Statements"]["Statement"]) if analysis else None
    )
    return {
        "patient_id": record["UniqueCaseId"],
        "study_id": record["TwelveLeadId"],
        "study_dt": str(
            datetime.strptime(record["StdHdr"]["DevDateTime"], "%Y-%m-%dT%H:%M:%S")
        ),
        "age": int(record["PatientData"]["Age"]),
        "sex": record["PatientData"]["Sex"],
        "race": record["PatientData"].get("Race"),
        "interpretation": interpretation,
        "measurements": get_machine_measurements_zoll(record),
        "device": "ZOLL " + record["DeviceConfiguration"]["Dept"],
        "filename": record["Filename"],
    }


def parse_ecg_zoll(
    record: Dict[str, Any],
) -> Tuple[Dict[str, np.ndarray], None, int, Dict[str, Any]]:
    """Parse a ZOLL JSON record.

    Parameters
    ----------
    record : dict
        Decoded ZOLL JSON object.

    Returns
    -------
    tuple of (rhythm_data, None, sampling_rate, metadata)
        Median beat is not parsed for ZOLL records.
    """
    sampling_rate = record["SampleRate"]
    rhythm_data = {
        key.split("Lead")[-1]: np.array(data, dtype=np.int16) * 0.0025
        for key, data in record["LeadData"].items()
        if key.split("Lead")[-1] in ORDERED_LEADNAMES
    }
    return rhythm_data, None, sampling_rate, get_demographic_metadata_zoll(record)


# CODE-15% HDF5 files use these lead names; positionally equivalent to
# ORDERED_LEADNAMES (DI↔I, DII↔II, DIII↔III, AVR↔aVR, AVL↔aVL, AVF↔aVF).
_CODE15_LEAD_NAMES: List[str] = [
    "DI",
    "DII",
    "DIII",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
]
_CODE15_SAMPLING_RATE: float = 400.0


def _read_wfdb(record_path: Union[str, Path]) -> Tuple[np.ndarray, float]:
    """Read a WFDB record and return a (12, T) mV array and sampling rate.

    Parameters
    ----------
    record_path : str or Path
        Record stem path (no .hea/.dat extension).

    Returns
    -------
    x : np.ndarray of shape (12, T), dtype float32
    sampling_rate : float
    """
    try:
        import wfdb
    except ImportError:
        raise ImportError("wfdb is required: pip install wfdb")
    rec = wfdb.rdrecord(str(record_path))
    # normalize to lowercase for case-insensitive matching (e.g. PTB-XL stores
    # 'AVR' while our standard is 'aVR').
    sig_index = {name.lower(): i for i, name in enumerate(rec.sig_name)}
    missing = [lead for lead in ORDERED_LEADNAMES if lead.lower() not in sig_index]
    if missing:
        raise ValueError(f"Record {record_path} is missing leads: {missing}")
    x = np.stack(
        [rec.p_signal[:, sig_index[lead.lower()]] for lead in ORDERED_LEADNAMES],
        axis=0,
    ).astype(np.float32)
    return x, float(rec.fs)


def read_ecg_ptbxl(
    record_path: Union[str, Path],
) -> Tuple[np.ndarray, float]:
    """Read a PTB-XL WFDB record.

    Parameters
    ----------
    record_path : str or Path
        Path to the record stem (no extension), e.g.
        data/pretraining/PTB-XL/records500/00000/00001_hr.

    Returns
    -------
    x : np.ndarray of shape (12, T), dtype float32
        Signal in millivolts, leads in ORDERED_LEADNAMES order.
    sampling_rate : float
    """
    return _read_wfdb(record_path)


def read_ecg_mimic(
    record_path: Union[str, Path],
) -> Tuple[np.ndarray, float]:
    """Read a MIMIC-IV-ECG WFDB record.

    Parameters
    ----------
    record_path : str or Path
        Path to the record stem (no extension), e.g.
        data/pretraining/MIMIC/files/p1000/p10000032/s40689238/40689238.

    Returns
    -------
    x : np.ndarray of shape (12, T), dtype float32
        Signal in millivolts, leads in ORDERED_LEADNAMES order.
    sampling_rate : float
    """
    return _read_wfdb(record_path)


def read_ecg_code15(
    hdf5_path: Union[str, Path],
    exam_id: int,
) -> Tuple[np.ndarray, float]:
    """Read a single exam from a CODE-15% HDF5 part file.

    Parameters
    ----------
    hdf5_path : str or Path
        Path to an exams_partN.hdf5 file.
    exam_id : int
        Exam identifier to extract.

    Returns
    -------
    x : np.ndarray of shape (12, T), dtype float32
        Signal in millivolts at 400 Hz, leads in ORDERED_LEADNAMES order.
    sampling_rate : float
        Always 400.0.
    """
    try:
        import h5py
    except ImportError:
        raise ImportError("h5py is required: pip install h5py")
    with h5py.File(hdf5_path, "r") as f:
        exam_ids = f["exam_id"][:]
        idx = np.where(exam_ids == exam_id)[0]
        if len(idx) == 0:
            raise KeyError(f"exam_id {exam_id} not found in {hdf5_path}")
        x = f["tracings"][idx[0]]
    if x.shape[0] != 12:
        x = x.T  # (T, 12) → (12, T)
    return x.astype(np.float32), _CODE15_SAMPLING_RATE


def iter_ecg_code15(
    hdf5_path: Union[str, Path],
) -> Iterator[Tuple[int, np.ndarray, float]]:
    """Yield (exam_id, x, sampling_rate) for every exam in an HDF5 part.

    Opens the file once and streams all exams sequentially — more efficient
    than calling :func:`read_ecg_code15` per exam when processing a whole part.

    Parameters
    ----------
    hdf5_path : str or Path
        Path to an exams_partN.hdf5 file.

    Yields
    ------
    exam_id : int
    x : np.ndarray of shape (12, T), dtype float32
        Leads in ORDERED_LEADNAMES order.
    sampling_rate : float
        Always 400.0.
    """
    try:
        import h5py
    except ImportError:
        raise ImportError("h5py is required: pip install h5py")
    with h5py.File(hdf5_path, "r") as f:
        exam_ids = f["exam_id"][:]
        n = len(exam_ids)
        for i in range(n):
            x = f["tracings"][i]
            if x.shape[0] != 12:
                x = x.T
            yield int(exam_ids[i]), x.astype(np.float32), _CODE15_SAMPLING_RATE


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _preprocess_waveform(
    x: np.ndarray,
    sampling_rate: float,
    output_sampling_rate: int,
    dtype: str,
) -> np.ndarray:
    """Resample and remove baseline wander from an already-stacked (12, T) array."""
    x = fill_nan_linear(x)
    if sampling_rate != output_sampling_rate:
        x = resample_ecg(x, sampling_rate, output_sampling_rate)
    return remove_baseline_wander(x, output_sampling_rate).astype(dtype)


def _build_ecg_metadata(
    x: np.ndarray,
    output_sampling_rate: int,
    original_sampling_rate: float,
    dtype: str,
) -> Dict[str, Any]:
    return {
        "dim": list(x.shape),
        "leadnames": ORDERED_LEADNAMES,
        "dtype": dtype,
        "frequency": output_sampling_rate,
        "original_frequency": int(original_sampling_rate),
        "mv_per_unit": 1.0,
    }


def _save_ecg_output(
    x: np.ndarray,
    demographic_metadata: Dict[str, Any],
    ecg_metadata: Dict[str, Any],
    output_dir: Path,
    x_median: Optional[np.ndarray] = None,
) -> None:
    """Write ECG arrays and metadata under <output_dir>/<study_id>/."""
    study_dir = Path(output_dir) / str(demographic_metadata["study_id"])
    study_dir.mkdir(parents=True, exist_ok=True)
    np.save(study_dir / "data.npy", x)
    if x_median is not None:
        np.save(study_dir / "median_beat.npy", x_median)
    with open(study_dir / "ecg_metadata.json", "w") as f:
        json.dump(ecg_metadata, f)
    with open(study_dir / "demographic_metadata.json", "w") as f:
        json.dump(demographic_metadata, f)


def preprocess_and_save_ecg(
    filepath: Optional[Union[str, Path]] = None,
    data: Optional[Union[str, Dict[str, Any]]] = None,
    output_dir: Optional[Path] = None,
    output_sampling_rate: int = 500,
    return_ecg: bool = False,
    dtype: str = "float32",
) -> Optional[Dict[str, Any]]:
    """Parse, preprocess, and optionally save a single ECG record.

    Auto-detects the source format from the XML root tag or the type of
    data.  Writes data.npy, median_beat.npy (when available), ecg_metadata.json, and demographic_metadata.json under
    <output_dir>/<study_id>/.

    Parameters
    ----------
    filepath : str or Path, optional
        Path to an XML file (MUSE, Cardiolex, Lifepak, or HL7 aECG).
    data : str or dict, optional
        Raw XML string or decoded ZOLL JSON dict.  One of filepath or
        data must be provided.
    output_dir : Path, optional
        Directory under which per-study subdirectories are created.
        Required unless return_ecg=True.
    output_sampling_rate : int
        Target sampling rate in Hz (default 500).
    return_ecg : bool
        When True, return a dict with data, median_beat, ecg_metadata, and demographic_metadata instead of (or in
        addition to) writing files.
    dtype : str
        NumPy dtype for saved arrays (default "float32").

    Returns
    -------
    dict or None
        Returned only when return_ecg=True.
    """
    if filepath is None and data is None:
        raise ValueError("One of filepath or data must be provided")
    if output_dir is None and not return_ecg:
        raise ValueError("output_dir is required when return_ecg=False")

    tree = None
    if isinstance(data, dict):
        rhythm_data, median_data, sampling_rate, metadata = parse_ecg_zoll(data)
    elif isinstance(data, str):
        tree = etree.ElementTree(etree.fromstring(data.encode()))
    elif filepath is not None:
        tree = etree.parse(str(filepath))
    else:
        raise ValueError("filepath or data must be provided")

    if tree is not None:
        root_name = tree.docinfo.root_name
        if root_name == "RestingECG":
            rhythm_data, median_data, sampling_rate, metadata = parse_ecg_muse(tree)
        elif root_name == "RestECG":
            rhythm_data, median_data, sampling_rate, metadata = parse_ecg_cardiolex(
                tree
            )
        elif root_name == "Report":
            rhythm_data, median_data, sampling_rate, metadata = parse_ecg_lifepak(tree)
        elif root_name == "AnnotatedECG":
            rhythm_data, median_data, sampling_rate, metadata = parse_ecg_hl7(tree)
        else:
            raise ValueError(f"Unrecognised XML root tag: '{root_name}'")

    x_rhythm = _stack_leads(rhythm_data, sampling_rate, output_sampling_rate).astype(
        dtype
    )
    x_median = None
    if median_data is not None:
        x_median = _stack_leads(
            median_data, sampling_rate, output_sampling_rate
        ).astype(dtype)

    ecg_metadata = {
        "dim": list(x_rhythm.shape),
        "leadnames": ORDERED_LEADNAMES,
        "dtype": dtype,
        "frequency": output_sampling_rate,
        "original_frequency": sampling_rate,
        "mv_per_unit": 1.0,
    }

    if output_dir is not None:
        _save_ecg_output(x_rhythm, metadata, ecg_metadata, output_dir, x_median)

    if return_ecg:
        return {
            "data": x_rhythm,
            "median_beat": x_median,
            "ecg_metadata": ecg_metadata,
            "demographic_metadata": metadata,
        }
    return None


def preprocess_and_save_ecg_ptbxl(
    record_path: Union[str, Path],
    output_dir: Path,
    metadata_row: Optional[Dict[str, Any]] = None,
    output_sampling_rate: int = 500,
    dtype: str = "float32",
) -> None:
    """Preprocess a PTB-XL WFDB record and save in the standard fibrillate format.

    Parameters
    ----------
    record_path : str or Path
        Record stem (no extension), e.g. PTB-XL/records500/00000/00001_hr.
    output_dir : Path
        Directory under which <study_id>/ subdirectories are created.
    metadata_row : dict, optional
        Row from ptbxl_database.csv as a dict; should include ecg_id, patient_id, age, and sex.
    """
    x, sampling_rate = read_ecg_ptbxl(record_path)
    x = _preprocess_waveform(x, sampling_rate, output_sampling_rate, dtype)

    meta = metadata_row or {}
    study_id = str(int(meta["ecg_id"])) if "ecg_id" in meta else Path(record_path).stem

    _save_ecg_output(
        x,
        demographic_metadata={
            "study_id": study_id,
            "patient_id": _safe_int(meta.get("patient_id")),
            "age": _safe_int(meta.get("age")),
            "sex": meta.get("sex"),
        },
        ecg_metadata=_build_ecg_metadata(x, output_sampling_rate, sampling_rate, dtype),
        output_dir=output_dir,
    )


def preprocess_and_save_ecg_code15(
    x: np.ndarray,
    sampling_rate: float,
    exam_id: int,
    output_dir: Path,
    metadata_row: Optional[Dict[str, Any]] = None,
    output_sampling_rate: int = 500,
    dtype: str = "float32",
) -> None:
    """Preprocess a CODE-15% waveform and save in the standard fibrillate format.

    Parameters
    ----------
    x : np.ndarray of shape (12, T)
        Waveform yielded by :func:`iter_ecg_code15`.
    sampling_rate : float
        Native sampling rate (400 Hz for CODE-15%).
    exam_id : int
        Exam identifier used as study_id.
    output_dir : Path
        Directory under which <study_id>/ subdirectories are created.
    metadata_row : dict, optional
        Row from exams.csv as a dict; should include patient_id, age, and is_male.
    """
    x = _preprocess_waveform(x, sampling_rate, output_sampling_rate, dtype)

    meta = metadata_row or {}
    death = meta.get("death")
    timey = meta.get("timey")

    _save_ecg_output(
        x,
        demographic_metadata={
            "study_id": str(exam_id),
            "patient_id": _safe_int(meta.get("patient_id")),
            "age": _safe_int(meta.get("age")),
            "is_male": _safe_int(meta.get("is_male")),
            "days_to_mortality": timey if (death is True or death == 1) else None,
            "days_to_last_follow_up": timey,
        },
        ecg_metadata=_build_ecg_metadata(x, output_sampling_rate, sampling_rate, dtype),
        output_dir=output_dir,
    )


def preprocess_and_save_ecg_mimic(
    record_path: Union[str, Path],
    output_dir: Path,
    metadata_row: Optional[Dict[str, Any]] = None,
    output_sampling_rate: int = 500,
    dtype: str = "float32",
) -> None:
    """Preprocess a MIMIC-IV-ECG WFDB record and save in the standard fibrillate format.

    Parameters
    ----------
    record_path : str or Path
        Record stem (no extension), e.g.
        MIMIC-IV-ECG/files/p10/p10000032/s40689238/40689238.
    output_dir : Path
        Directory under which <study_id>/ subdirectories are created.
    metadata_row : dict, optional
        Row from record_list.csv as a dict; should include study_id, subject_id, age, and sex when available.
    """
    x, sampling_rate = read_ecg_mimic(record_path)
    x = _preprocess_waveform(x, sampling_rate, output_sampling_rate, dtype)

    meta = metadata_row or {}
    study_id = str(meta.get("study_id", Path(record_path).parent.name))

    _save_ecg_output(
        x,
        demographic_metadata={
            "study_id": study_id,
            "patient_id": _safe_int(meta.get("subject_id")),
            "age": _safe_int(meta.get("age")),
            "sex": meta.get("sex"),
        },
        ecg_metadata=_build_ecg_metadata(x, output_sampling_rate, sampling_rate, dtype),
        output_dir=output_dir,
    )
