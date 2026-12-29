"""MEGC-2019 composite cohort. Preserve the spreadsheet order until filtering."""

from pathlib import Path

import numpy as np
import pandas as pd
from skimage.transform import resize as sk_resize


def read_smic(path):
    df = pd.read_excel(path)
    df = df.drop("Unnamed: 0", axis=1, errors="ignore")
    df["n_frames"] = df["offset"] - df["onset"] + 1
    # Set apex at the halfway of onset and offset
    df["apex"] = df["onset"] + ((df["offset"] - df["onset"]) / 2).astype("int")
    return df


def read_casme2(path):
    df = pd.read_excel(path)
    df = df.drop(["Unnamed: 2", "Unnamed: 6"], axis=1)
    df = df.rename(
        columns={
            "Estimated Emotion": "emotion",
            "Subject": "subject",
            "Filename": "material",
            "OnsetFrame": "onset",
            "ApexFrame": "apex",
            "OffsetFrame": "offset",
            "Action Units": "AU",
        }
    )
    df["subject"] = df["subject"].apply(lambda x: f"{x:02d}")
    # Mistake in file, change offset to 91
    df.loc[60, "offset"] = 91
    # Missing apex in file, change based on optical flow
    samples_missing_apex = [
        29,
        35,
        43,
        45,
        51,
        53,
        60,
        117,
        118,
        126,
        136,
        147,
        155,
        168,
        170,
        177,
        202,
        203,
        234,
        237,
        238,
    ]
    estimated_apexes = [
        279,
        68,
        77,
        81,
        166,
        100,
        78,
        187,
        89,
        80,
        88,
        134,
        231,
        53,
        329,
        111,
        91,
        103,
        98,
        153,
        98,
    ]
    df.loc[samples_missing_apex, "apex"] = estimated_apexes
    df["n_frames"] = df["offset"] - df["onset"] + 1
    return df


def read_samm(path):
    df = pd.read_excel(path)
    # Preprocess the dataframe as it contains some text
    cols = df.loc[12].tolist()
    data = df.iloc[13:].reset_index()
    new_cols = {df.columns.tolist()[i]: cols[i] for i in range(len(cols))}
    df = pd.DataFrame(data).rename(columns=new_cols)

    df = df.rename(
        columns={
            "Estimated Emotion": "emotion",
            "Subject": "subject",
            "Filename": "material",
            "Onset Frame": "onset",
            "Apex Frame": "apex",
            "Offset Frame": "offset",
            "Action Units": "AU",
        }
    )
    df["emotion"] = df["emotion"].replace({"Others": "others"})
    # Mistake in file, change offset
    df.loc[56, "offset"] = 5739
    # Missing apex in file, change based on optical flow
    df.loc[[125, 132, 133], "apex"] = [1105, 4945, 5130]
    df["n_frames"] = df["offset"] - df["onset"] + 1
    return df


# Each optical-flow array contains one row per annotation, before MEGC exclusions.
SOURCES = {
    "smic": (read_smic, "SMIC_all_cropped/smic.xlsx", "SMIC_all_cropped/Smicuv_frames_secrets_of_OF.npy"),
    "casme2": (read_casme2, "CASME2/CASME2-coding-updated.xlsx", "CASME2/Casme2uv_frames_secrets_of_OF.npy"),
    "samm": (read_samm, "SAMM/SAMM_Micro_FACS_Codes_v2.xlsx", "SAMM/Sammuv_frames_secrets_of_OF.npy"),
}


def filter_megc(frames):
    df = pd.concat(frames, ignore_index=True, sort=False)
    df["n_frames"] = df["n_frames"].astype(int)
    df.insert(5, "apexf", df["apex"] - df["onset"])
    df = df[["subject", "emotion", "material", "onset", "apexf", "apex", "dataset", "offset", "n_frames"]]
    # Set correct emotions for megc
    df.loc[
        df["emotion"].isin(
            [
                "Anger",
                "Contempt",
                "Disgust",
                "Sadness",
                "Fear",
                "disgust",
                "repression",
            ]
        ),
        "emotion",
    ] = "negative"
    df.loc[df["emotion"].isin(["Happiness", "happiness"]), "emotion"] = "positive"
    df.loc[df["emotion"] == "Surprise", "emotion"] = "surprise"
    # Remove samples that do not belong to megc
    indices_to_remove = df[
        df["emotion"].isin(["fear", "sadness", "others", "Other"])
    ]["emotion"].index.tolist()
    indices_to_remove.extend(
        df[(df["subject"] == "04") & (df["material"] == "EP12_01f")].index.tolist()
    )
    indices_to_remove.extend(
        df[(df["subject"] == "05") & (df["material"] == "EP12_03f")].index.tolist()
    )
    indices_to_remove.extend(
        df[(df["subject"] == "24") & (df["material"] == "EP02_07")].index.tolist()
    )
    return df.drop(indices_to_remove)


class Megc:
    """Load the three components as one aligned pool for subject-wise splits."""

    def __init__(self, root, resize=224, optical_flow=True):
        if not optical_flow:
            raise ValueError("MEGC training requires precomputed optical flow")
        root = Path(root).expanduser()
        frames = []
        flows = []
        for name, (reader, annotations, array) in SOURCES.items():
            frame = reader(root / annotations)
            frame["dataset"] = name
            flow = np.load(root / array, mmap_mode="r", allow_pickle=False)
            if flow.ndim != 4 or flow.shape[:2] != (len(frame), 3):
                raise ValueError(f"{array}: expected ({len(frame)}, 3, H, W), got {flow.shape}")
            if resize:
                flow = sk_resize(flow, (len(frame), 3, resize, resize), anti_aliasing=True)
            frames.append(frame)
            flows.append(flow)

        cohort = filter_megc(frames)
        counts = cohort.groupby("dataset").subject.agg(["size", "nunique"]).to_dict("index")
        for name, samples, subjects in [("casme2", 145, 24), ("samm", 133, 28), ("smic", 164, 16)]:
            if counts.get(name) != {"size": samples, "nunique": subjects}:
                raise ValueError(
                    f"{name}: expected {samples} samples and {subjects} subjects after filtering. "
                    f"Check the annotation version and subject ID format. Observed: {counts.get(name)}"
                )
        if cohort.groupby("subject")["dataset"].nunique().max() > 1:
            raise ValueError("Subject identifiers must be unique across datasets")
        self.data = np.concatenate(flows)[cohort.index.to_numpy()]
        self.data_frame = cohort.reset_index(drop=True)
