import re
import pandas as pd
from datasketch import MinHash, MinHashLSH

BANNED_KEYWORDS = [
    "endosulfan", "monocrotophos", "phorate", "methyl parathion",
    "carbofuran", "methomyl", "DDT", "aldicarb"
]
OUT_OF_SCOPE_CATEGORIES = ["Animal Husbandry", "Fisheries", "Credit", "Loan", "Veterinary"]

def clean_kcc_pipeline(input_csvs, output_csv="kcc_clean_all.csv"):
    dfs = [pd.read_csv(f) for f in input_csvs]
    df = pd.concat(dfs, ignore_index=True).dropna(subset=["QueryText", "KccAns"])
    df = df[~df["Category"].isin(OUT_OF_SCOPE_CATEGORIES)]
    pattern = "|".join(BANNED_KEYWORDS)
    df = df[~df["KccAns"].str.contains(pattern, case=False, na=False)]

    lsh = MinHashLSH(threshold=0.85, num_perm=128)
    keep_indices = []
    for idx, text in enumerate(df["QueryText"].astype(str)):
        mh = MinHash(num_perm=128)
        for token in set(re.sub(r"[^\w\s]", "", text.lower()).split()):
            mh.update(token.encode("utf-8"))
        if not lsh.query(mh):
            lsh.insert(f"q_{idx}", mh)
            keep_indices.append(idx)

    clean_df = df.iloc[keep_indices].reset_index(drop=True)
    clean_df.to_csv(output_csv, index=False)
    print(f"Saved {len(clean_df)} deduplicated & safety-filtered rows to {output_csv}")

if __name__ == "__main__":
    print("Data cleaning pipeline ready.")