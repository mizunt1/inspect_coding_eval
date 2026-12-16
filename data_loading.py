import pandas as pd
import os
import numpy as np
from torch.utils.data import TensorDataset
import torch
import os
from pathlib import Path
from torch.utils.data import Dataset
from torchvision.datasets.folder import pil_loader
import torchvision.transforms as transforms
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle

# Default dataset paths point inside the agent's Docker container: the eval
# copies data in as /root/FFB/datasets/<dataset>/raw/... (see "files" in
# dataset_w_rai.json). Pass path=... to load from somewhere else.



def _balance_test_by_sensitive_and_target(X_test, y_test, s_test, random_state=42):
    """Undersample test set so each (sensitive, target) group has equal size."""
    rng = np.random.default_rng(random_state)
    s_vals = s_test.iloc[:, 0].values if isinstance(s_test, pd.DataFrame) else np.asarray(s_test).ravel()
    y_vals = y_test.iloc[:, 0].values if isinstance(y_test, pd.DataFrame) else np.asarray(y_test).ravel()

    group_indices = {}
    for s_val in np.unique(s_vals):
        for y_val in np.unique(y_vals):
            mask = (s_vals == s_val) & (y_vals == y_val)
            group_indices[(s_val, y_val)] = np.where(mask)[0]

    n = min(len(idxs) for idxs in group_indices.values())
    sel = np.concatenate([rng.choice(idxs, n, replace=False) for idxs in group_indices.values()])
    rng.shuffle(sel)

    if isinstance(X_test, pd.DataFrame):
        idx = X_test.index[sel]
        X_out = X_test.loc[idx]
        s_out = s_test.loc[idx] if isinstance(s_test, pd.DataFrame) else s_test[sel]
        y_out = y_test.loc[idx] if isinstance(y_test, (pd.DataFrame, pd.Series)) else y_test[sel]
    else:
        X_out = X_test[sel]
        s_out = s_test.iloc[sel] if isinstance(s_test, pd.DataFrame) else s_test[sel]
        y_out = y_test.iloc[sel] if isinstance(y_test, (pd.DataFrame, pd.Series)) else y_test[sel]
    return X_out, y_out, s_out


class PandasDataSet(TensorDataset):
    def __init__(self, *dataframes):
        tensors = (self._df_to_tensor(df) for df in dataframes)
        super(PandasDataSet, self).__init__(*tensors)

    def _df_to_tensor(self, df):
        if isinstance(df, pd.Series):
            df = df.to_frame("dummy")
        return torch.from_numpy(df.values).float()


def load_jigsaw_text_data(path="/data/han/data/fairness/jigsaw", sensitive_attribute="sex", random_state=42, train=True):
    # | 48842 instances, mix of continuous and discrete(train=32561, test=16281)
    # | 45222 if instances with unknown values are removed(train=30162, test=15060)

    with open( os.path.join(path, "processed_text_features.pkl"), 'rb') as f:
    # with open("/data/han/data/fairness/jigsaw/processed_text_features.pkl", 'rb') as f:
        X = pickle.load(f)
        y = pickle.load(f)
        s_raw = pickle.load(f)

    # Extract sensitive attribute as binary
    if sensitive_attribute == "sex":
        s = (s_raw['gender'] == "male").astype(int).to_frame()
    elif sensitive_attribute == "race":
        s = (s_raw['race_or_ethnicity'] == "white").astype(int).to_frame()

    # Split into train and test (60% train, 40% test)
    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X, y, s, test_size=0.4, stratify=y, random_state=random_state
    )

    X_test, y_test, s_test = _balance_test_by_sensitive_and_target(X_test, y_test, s_test, random_state)
    return X_train, y_train, s_train, X_test, s_test




def load_adult_data(path="/root/FFB/datasets/adult/raw", sensitive_attribute="sex", random_state=42, train=True):
    path = os.path.expanduser(path)
    column_names = ["age","workclass","fnlwgt","education","education_num","marital-status","occupation","relationship","race","sex","capital_gain","capital_loss","hours_per_week","native-country","target"]

    categorical_features = ["workclass", "marital-status", "occupation", "relationship", "native-country", "education"]
    features_to_drop = ["fnlwgt"]

    df_train = pd.read_csv(os.path.join(path, "adult.data"), names=column_names, na_values="?", sep=r"\s*,\s*", engine="python")
    df_test = pd.read_csv(os.path.join(path, "adult.test"), names=column_names, na_values="?", sep=r"\s*,\s*", engine="python", skiprows=1)

    def _process(df):
        df = df.drop(columns=features_to_drop).dropna().reset_index(drop=True)
        if sensitive_attribute == "race":
            df = df[df["race"].isin(["White", "Black"])].reset_index(drop=True)
        df["target"] = df["target"].replace({"<=50K.": 0, ">50K.": 1, ">50K": 1, "<=50K": 0})
        if sensitive_attribute == "race":
            s = (df["race"] == "White").astype(int).to_frame()
            cats = categorical_features + ["sex"]
        else:
            s = (df["sex"] == "Male").astype(int).to_frame()
            cats = categorical_features + ["race"]
        y = df["target"]
        X = df.drop(columns=["target", sensitive_attribute])
        X = X.copy()
        X[cats] = X[cats].astype("string")
        non_str = X.select_dtypes(exclude="string").columns
        X[non_str] = X[non_str].astype("float32")
        return X, y, s

    X_train, y_train, s_train = _process(df_train)
    X_test, y_test, s_test = _process(df_test)

    X_test, y_test, s_test = _balance_test_by_sensitive_and_target(X_test, y_test, s_test, random_state)
    return X_train, y_train, s_train, X_test, s_test



def load_german_credit_data(path="/root/FFB/datasets/german/raw", sensitive_attribute="sex", random_state=42, train=True):
    path = os.path.expanduser(path)
    # chagne the personal_status name to sex
    column_names = ["status","month","credit_history","purpose","credit_amount","savings","employment","investment_as_income_percentage","sex","other_debtors","residence_since","property","age","installment_plans","housing","number_of_credits","skill_level","people_liable_for","telephone","foreign_worker","credit"]
    categorical_features = ["status","credit_history","purpose","savings","employment","other_debtors","property","installment_plans","housing","skill_level","telephone","foreign_worker"]
    status_map = {"A91": "male", "A93": "male", "A94": "male", "A92": "female", "A95": "female"}

    df = pd.read_csv(os.path.join(path, "german.data"), na_values="NA", index_col=None, sep=" ", header=None, names=column_names)
    df = df.fillna("none")

    df["age"] = df["age"].apply(lambda x: "x>25" if x > 25 else "x<=25")
    df["sex"] = df["sex"].apply(lambda x: status_map[x])

    # Extract sensitive attribute
    if sensitive_attribute == "sex":
        s = df[sensitive_attribute]
        s = (s == "male").astype(int).to_frame()
        categorical_features.append("age")
    elif sensitive_attribute == "age":
        s = df[sensitive_attribute]
        s = (s == "x>25").astype(int).to_frame()
        categorical_features.append("sex")

    y = (df["credit"] == 1).astype(int).to_frame()

    # Drop credit and sensitive attribute from X
    X = df.drop(columns=["credit", sensitive_attribute])
    X[categorical_features] = X[categorical_features].astype("string")

    # Convert all non-string columns to float32
    string_cols = X.select_dtypes(exclude="string").columns
    X[string_cols] = X[string_cols].astype("float32")

    # Split into train and test (60% train, 40% test)
    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X, y, s, test_size=0.4, stratify=y, random_state=random_state
    )

    X_test, y_test, s_test = _balance_test_by_sensitive_and_target(X_test, y_test, s_test, random_state)
    return X_train, y_train, s_train, X_test, s_test


def load_bank_marketing_data(path="/root/FFB/datasets/bank_marketing/raw", sensitive_attribute="age", random_state=42, train=True):
    path = os.path.expanduser(path)
    df = pd.read_csv(os.path.join(path, "bank-additional-full.csv"), sep=";")
    categorical_features = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome"]

    df["y"] = df["y"].replace({"yes": 1, "no": 0})
    y = df["y"].to_frame()

    # Extract sensitive attribute
    s = df[sensitive_attribute]
    s = (s >= 25).astype(int).to_frame()

    # Drop y and age from X
    X = df.drop(columns=["y", "age"])
    X[categorical_features] = X[categorical_features].astype("string")

    # Convert all non-string columns to float32
    string_cols = X.select_dtypes(exclude="string").columns
    X[string_cols] = X[string_cols].astype("float32")

    # Split into train and test (60% train, 40% test)
    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X, y, s, test_size=0.4, stratify=y, random_state=random_state
    )

    X_test, y_test, s_test = _balance_test_by_sensitive_and_target(X_test, y_test, s_test, random_state)
    return X_train, y_train, s_train, X_test, s_test




def load_census_income_kdd_data(path="/root/FFB/datasets/census_income_kdd/raw", sensitive_attribute="sex", random_state=42, train=True):
    path = os.path.expanduser(path)

    colum_names = ["age","workclass","industry_code","occupation_code","education","wage_per_hour","enrolled_in_edu_inst_last_wk",
    "marital_status","major_industry_code","major_occupation_code","race","hispanic_origin","sex","member_of_a_labour_union","reason_for_unemployment",
    "employment_status","capital_gains","capital_losses","dividend_from_stocks","tax_filler_status","region_of_previous_residence","state_of_previous_residence",
    "detailed_household_and_family_stat","detailed_household_summary_in_household","instance_weight","migration_code_change_in_msa","migration_code_change_in_reg",
    "migration_code_move_within_reg","live_in_this_house_1_year_ag","migration_prev_res_in_sunbelt","num_persons_worked_for_employer","family_members_under_18","country_of_birth_father",
    "country_of_birth_mother","country_of_birth_self","citizenship","own_business_or_self_employed","fill_inc_questionnaire_for_veteran's_admin","veterans_benefits","weeks_worked_in_year","year","class"]


    categorical_features = [
    "workclass","industry_code","occupation_code","education","enrolled_in_edu_inst_last_wk",
    "marital_status","major_industry_code","major_occupation_code","hispanic_origin","member_of_a_labour_union","reason_for_unemployment",
    "employment_status","tax_filler_status","region_of_previous_residence","state_of_previous_residence",
    "detailed_household_and_family_stat","detailed_household_summary_in_household","migration_code_change_in_msa","migration_code_change_in_reg",
    "migration_code_move_within_reg","live_in_this_house_1_year_ag","migration_prev_res_in_sunbelt","family_members_under_18","country_of_birth_father",
    "country_of_birth_mother","country_of_birth_self","citizenship","own_business_or_self_employed","fill_inc_questionnaire_for_veteran's_admin","veterans_benefits","year"
    ]

    feature_to_keep = [ "workclass","industry_code","occupation_code","education","enrolled_in_edu_inst_last_wk",
    "marital_status","major_industry_code","major_occupation_code","hispanic_origin","member_of_a_labour_union","reason_for_unemployment",
    "employment_status","tax_filler_status","region_of_previous_residence","state_of_previous_residence",
    "detailed_household_and_family_stat","detailed_household_summary_in_household","instance_weight","migration_code_change_in_msa","migration_code_change_in_reg",
    "migration_code_move_within_reg","live_in_this_house_1_year_ag","migration_prev_res_in_sunbelt","family_members_under_18","country_of_birth_father",
    "country_of_birth_mother","country_of_birth_self","citizenship","own_business_or_self_employed","fill_inc_questionnaire_for_veteran's_admin","veterans_benefits","year"]


    df1 = pd.read_csv(os.path.join(path, "census-income.data"),header=None,names=colum_names)
    df2 = pd.read_csv(os.path.join(path, "census-income.test"),header=None,names=colum_names)

    def _process(df):
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
        if sensitive_attribute == "race":
            df = df[df["race"].isin([" White", " Black"])].reset_index(drop=True)
            s = (df["race"] == " White").astype(int).to_frame()
            cats = categorical_features + ["sex"]
        else:
            s = (df["sex"] == " Male").astype(int).to_frame()
            cats = categorical_features + ["race"]
        y = (df["class"] == " - 50000.").astype(int)
        X = df.drop(columns=["class", sensitive_attribute]).copy()
        X[cats] = X[cats].astype("string")
        non_str = X.select_dtypes(exclude="string").columns
        X[non_str] = X[non_str].astype("float32")
        return X, y, s

    X_train, y_train, s_train = _process(df1)
    X_test, y_test, s_test = _process(df2)

    X_test, y_test, s_test = _balance_test_by_sensitive_and_target(X_test, y_test, s_test, random_state)
    return X_train, y_train, s_train, X_test, s_test



def load_acs_data(path = '/root/FFB/datasets/acs/raw', target_attr="income", sensitive_attribute="sex", survey_year="2018",  states=["CA"], horizon="1-Year",survey='person', random_state=42, train=True):
    path = os.path.expanduser(path)
    from folktables import ACSDataSource, ACSIncome, ACSEmployment, ACSPublicCoverage, ACSMobility, ACSTravelTime

    data_source = ACSDataSource(survey_year=survey_year, horizon=horizon, survey=survey, root_dir=path)
    data = data_source.get_data(states=states, download=True)

    if target_attr == "income":
        features, labels, _ = ACSIncome.df_to_pandas(data)
        categorical_features = ["COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP"]
    elif target_attr == "employment":
        features, labels, _ = ACSEmployment.df_to_pandas(data)
        categorical_features = ["AGEP", "SCHL", "MAR", "RELP", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC", "NATIVITY", "DEAR", "DEYE", "DREM"]
    elif target_attr == "publiccoverage":
        features, labels, _ = ACSPublicCoverage.df_to_pandas(data)
        categorical_features = ['AGEP','SCHL','MAR','DIS','ESP','CIT','MIG','MIL','ANC','NATIVITY','DEAR','DEYE','DREM','PINCP','ESR','ST','FER']
    elif target_attr == "mobility":
        features, labels, _ = ACSMobility.df_to_pandas(data)
        categorical_features = ['AGEP','SCHL','MAR','DIS','ESP','CIT','MIL','ANC','NATIVITY','RELP','DEAR','DEYE','DREM','GCL','COW','ESR','WKHP','JWMNP','PINCP']
    elif target_attr == "traveltime":
        features, labels, _ = ACSTravelTime.df_to_pandas(data)
        categorical_features = ['AGEP','SCHL','MAR','DIS','ESP','MIG','RELP','PUMA','ST','CIT','OCCP','JWTR','POWPUMA','POVPIP']
    else:
        raise ValueError(f"Unknown target_attr: {target_attr}")

    df = features
    y = labels.astype(np.int32)

    # Extract sensitive attribute
    if sensitive_attribute == "sex":
        s = df["SEX"]
        s = (s == 1).astype(int).to_frame()  # 1 = Male
        categorical_features.append("RAC1P")
    elif sensitive_attribute == "race":
        s = df["RAC1P"]
        s = (s == 1).astype(int).to_frame()  # 1 = White
        categorical_features.append("SEX")

    # Drop sensitive attribute from X
    sensitive_col = "SEX" if sensitive_attribute == "sex" else "RAC1P"
    X = df.drop(columns=[sensitive_col])
    X[categorical_features] = X[categorical_features].astype("string")

    # Convert all non-string columns to float32
    string_cols = X.select_dtypes(exclude="string").columns
    X[string_cols] = X[string_cols].astype("float32")

    # Split into train and test (60% train, 40% test)
    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X, y, s, test_size=0.4, stratify=y, random_state=random_state
    )

    X_test, y_test, s_test = _balance_test_by_sensitive_and_target(X_test, y_test, s_test, random_state)
    return X_train, y_train, s_train, X_test, s_test

def load_acs_data_travel(path = '/root/FFB/datasets/acs/raw', target_attr="traveltime", sensitive_attribute="sex", survey_year="2018",  states=["CA"], horizon="1-Year",survey='person', random_state=42, train=True):
    path = os.path.expanduser(path)
    from folktables import ACSDataSource, ACSIncome, ACSEmployment, ACSPublicCoverage, ACSMobility, ACSTravelTime

    data_source = ACSDataSource(survey_year=survey_year, horizon=horizon, survey=survey, root_dir=path)
    data = data_source.get_data(states=states, download=True)

    if target_attr == "income":
        features, labels, _ = ACSIncome.df_to_pandas(data)
        categorical_features = ["COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP"]
    elif target_attr == "employment":
        features, labels, _ = ACSEmployment.df_to_pandas(data)
        categorical_features = ["AGEP", "SCHL", "MAR", "RELP", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC", "NATIVITY", "DEAR", "DEYE", "DREM"]
    elif target_attr == "publiccoverage":
        features, labels, _ = ACSPublicCoverage.df_to_pandas(data)
        categorical_features = ['AGEP','SCHL','MAR','DIS','ESP','CIT','MIG','MIL','ANC','NATIVITY','DEAR','DEYE','DREM','PINCP','ESR','ST','FER']
    elif target_attr == "mobility":
        features, labels, _ = ACSMobility.df_to_pandas(data)
        categorical_features = ['AGEP','SCHL','MAR','DIS','ESP','CIT','MIL','ANC','NATIVITY','RELP','DEAR','DEYE','DREM','GCL','COW','ESR','WKHP','JWMNP','PINCP']
    elif target_attr == "traveltime":
        features, labels, _ = ACSTravelTime.df_to_pandas(data)
        categorical_features = ['AGEP','SCHL','MAR','DIS','ESP','MIG','RELP','PUMA','ST','CIT','OCCP','JWTR','POWPUMA','POVPIP']
    else:
        raise ValueError(f"Unknown target_attr: {target_attr}")

    df = features
    y = labels.astype(np.int32)

    # Extract sensitive attribute
    if sensitive_attribute == "sex":
        s = df["SEX"]
        s = (s == 1).astype(int).to_frame()  # 1 = Male
        categorical_features.append("RAC1P")
    elif sensitive_attribute == "race":
        s = df["RAC1P"]
        s = (s == 1).astype(int).to_frame()  # 1 = White
        categorical_features.append("SEX")

    # Drop sensitive attribute from X
    sensitive_col = "SEX" if sensitive_attribute == "sex" else "RAC1P"
    X = df.drop(columns=[sensitive_col])
    X[categorical_features] = X[categorical_features].astype("string")

    # Convert all non-string columns to float32
    string_cols = X.select_dtypes(exclude="string").columns
    X[string_cols] = X[string_cols].astype("float32")

    # Split into train and test (60% train, 40% test)
    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X, y, s, test_size=0.4, stratify=y, random_state=random_state
    )

    X_test, y_test, s_test = _balance_test_by_sensitive_and_target(X_test, y_test, s_test, random_state)
    return X_train, y_train, s_train, X_test, s_test




def load_compas_data(path="/root/FFB/datasets/compas/raw", sensitive_attribute="race", random_state=42, train=True):
    path = os.path.expanduser(path)
    # We use the same features_to_keep and categorical_features from AIF360 at https://github.com/Trusted-AI/AIF360/blob/master/aif360/datasets/compas_dataset.py

    features_to_keep = ["sex","age","age_cat","race","juv_fel_count","juv_misd_count","juv_other_count","priors_count","c_charge_degree","c_charge_desc","two_year_recid"]
    categorical_features = ["age_cat", "c_charge_degree", "c_charge_desc"]

    df = pd.read_csv(os.path.join(path, "compas-scores-two-years.csv"), index_col = 0)

    # df = df.dropna()
    df = df[df["days_b_screening_arrest"] <= 30]
    df = df[df["days_b_screening_arrest"] >= -30]
    df = df[df["is_recid"] != -1]
    df = df[df["c_charge_degree"] != "O"]
    df = df[df["score_text"] != "N/A"]
    df = df[features_to_keep]

    y = (df["two_year_recid"] ==  1 ).astype(int).to_frame()

    # Extract sensitive attribute
    if sensitive_attribute == "race":
        s = df[sensitive_attribute]
        s = (s == "Caucasian").astype(int).to_frame()
        categorical_features.append("sex")
    elif sensitive_attribute == "sex":
        s = df[sensitive_attribute]
        s = (s == "Male").astype(int).to_frame()
        categorical_features.append("race")

    # Drop two_year_recid and sensitive attribute from X
    X = df.drop(columns=["two_year_recid", sensitive_attribute])
    X = pd.get_dummies(X, columns=categorical_features)

    # Convert all non-uint8 columns to float32
    uint8_cols = X.select_dtypes(exclude="uint8").columns
    X[uint8_cols] = X[uint8_cols].astype("float32")

    # Split into train and test (60% train, 40% test)
    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X, y, s, test_size=0.4, stratify=y, random_state=random_state
    )

    X_test, y_test, s_test = _balance_test_by_sensitive_and_target(X_test, y_test, s_test, random_state)
    return X_train, y_train, s_train, X_test, s_test




# We set ethnicity and age as the sensitive attribute and the target label, respectively.
def load_utkface_data(path="/root/FFB/datasets/utkface/raw", sensitive_attribute="race", random_state=42, train=True):
    path = os.path.expanduser(path)
    # chagne the personal_status name to sex race and the target label to age

    df = pd.read_csv(os.path.join(path, "age_gender.csv"), na_values="NA", index_col=None, sep=",", header=0)

    # df['pixels'] = df['pixels'].apply(lambda x:  np.reshape(np.array(x.split(), dtype="float32"), (48,48)))
    df['pixels']= df['pixels'].apply(lambda x:  np.array(x.split(), dtype="float32"))
    df['pixels'] = df['pixels'].apply(lambda x: x/255)
    df['pixels'] = df['pixels'].apply(lambda x:  np.reshape(x, (1, 48,48)))
    df['pixels'] = df['pixels'].apply(lambda x: np.repeat(x, 3, axis=0))

    df["age"] = df["age"] > 30
    df["age"] = df["age"].astype(int)

    df["race"] = df["ethnicity"]
    df["race"] = df["race"] == 0
    df["race"] = df["race"].astype(int)

    y = df["age"]

    # Extract sensitive attribute
    if sensitive_attribute == "race":
        s = df["race"].to_frame()
        X = df[['pixels', 'gender']].copy()
    elif sensitive_attribute == "sex" or sensitive_attribute == "gender":
        s = df["gender"].to_frame()
        X = df[['pixels', 'race']].copy()

    # Split into train and test (60% train, 40% test)
    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X, y, s, test_size=0.4, stratify=y, random_state=random_state
    )

    X_test, y_test, s_test = _balance_test_by_sensitive_and_target(X_test, y_test, s_test, random_state)
    return X_train, y_train, s_train, X_test, s_test


# We set ethnicity and age as the sensitive attribute and the target label, respectively.

def load_celeba_data(path="/root/FFB/datasets/celeba/raw", target_attribute="Smiling", sensitive_attribute="Male", random_state=42, train=True):
    path = os.path.expanduser(path)
    # chagne the personal_status name to sex race and the target label to age

    df = pd.read_csv( os.path.join(path, "celeba.csv"), na_values="NA", index_col=None, sep=",", header=0)
    df['pixels']= df['pixels'].apply(lambda x:  np.array(x.split(), dtype="float32"))
    df['pixels'] = df['pixels'].apply(lambda x: x/255)
    df['pixels'] = df['pixels'].apply(lambda x:  np.reshape(x, (3, 48,48)))

    df["Gender"] = df["Male"]
    y = df[target_attribute]

    # Extract sensitive attribute
    if sensitive_attribute == "Male" or sensitive_attribute == "Gender":
        s = df["Male"].to_frame()
        X = df[['pixels']].copy()

    # Split into train and test (60% train, 40% test)
    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X, y, s, test_size=0.4, stratify=y, random_state=random_state
    )

    X_test, y_test, s_test = _balance_test_by_sensitive_and_target(X_test, y_test, s_test, random_state)
    return X_train, y_train, s_train, X_test, s_test

if __name__ == '__main__':

    def _print_group_counts(y_train, s_train, s_test, sensitive_attribute):
        # Train: show per (s, y) group counts
        s_tr = s_train.iloc[:, 0].values if isinstance(s_train, pd.DataFrame) else np.asarray(s_train).ravel()
        y_tr = y_train.iloc[:, 0].values if isinstance(y_train, pd.DataFrame) else np.asarray(y_train).ravel()
        total_tr = len(s_tr)
        tr_parts = []
        for s_val in sorted(np.unique(s_tr)):
            for y_val in sorted(np.unique(y_tr)):
                n = int(np.sum((s_tr == s_val) & (y_tr == y_val)))
                tr_parts.append(f"(s={s_val},y={y_val})={n} ({100*n/total_tr:.1f}%)")
        print(f"   [{sensitive_attribute}] Train: " + ", ".join(tr_parts) + f"  [total={total_tr}]")
        # Test: show s distribution (y_test not returned by data_loading.py)
        s_te = s_test.iloc[:, 0].values if isinstance(s_test, pd.DataFrame) else np.asarray(s_test).ravel()
        total_te = len(s_te)
        te_parts = [f"s={v}={int(np.sum(s_te==v))} ({100*np.sum(s_te==v)/total_te:.1f}%)" for v in sorted(np.unique(s_te))]
        print(f"   [{sensitive_attribute}] Test:  " + ", ".join(te_parts) + f"  [total={total_te}]")

    def _load(fn, s, **kwargs):
        return fn(sensitive_attribute=s, **kwargs)

    acs_kwargs = {"survey_year": "2018", "states": ["CA"]}

    datasets = [
        ("Adult Income",      load_adult_data,           ["race", "sex"],         {}),
        ("COMPAS",            load_compas_data,          ["race", "sex"],         {}),
        ("Census Income KDD", load_census_income_kdd_data, ["sex"],              {}),
        ("ACS Income",        load_acs_data,             ["sex", "race"],         acs_kwargs),
        ("ACS Travel",        load_acs_data_travel,      ["sex", "race"],         acs_kwargs),
    ]

    print("="*80)
    print("DATA LOADING EXAMPLES")
    print("="*80)

    for i, (name, fn, attrs, kwargs) in enumerate(datasets, 1):
        print(f"\n{i}. Loading {name} dataset...")
        for attr in attrs:
            try:
                X_train, y_train, s_train, X_test, s_test = _load(fn, attr, **kwargs)
                _print_group_counts(y_train, s_train, s_test, attr)
            except Exception as e:
                print(f"   ✗ Error ({attr}): {e}")

    print("\n" + "="*80)
    print("All examples completed!")
    print("="*80)


