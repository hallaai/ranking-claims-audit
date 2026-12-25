"""Fetch KuaiRand-Pure (about 65 MB) into data/pure. Used by booking-offline-online and exposure-bias."""
from huggingface_hub import snapshot_download
snapshot_download("valeriol29/KuaiRand-Star", repo_type="dataset", revision="1fba3fae4c02cd4dfbf0b7bc90f515507f28e6cb", allow_patterns=["pure/*"], local_dir="data/pure")
