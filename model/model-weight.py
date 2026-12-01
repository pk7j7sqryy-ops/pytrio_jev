import os
import requests
import pytrio as trio
from datasets.utils import tqdm

service_client = trio.ServiceClient()
rest_client = service_client.create_rest_client()

checkpoint_id = "ckpt_7zu19ebh52ee"  # 当前权重 ID
response = rest_client.get_checkpoint_archive_url(checkpoint_id).result()
download_url = response.url
save_filename = f"{checkpoint_id}2.tar"

with requests.get(download_url, stream=True) as result:
    result.raise_for_status()
    with open(save_filename, "wb") as file:
        for chunk in tqdm(result.iter_content(chunk_size=8192)):
            file.write(chunk)

print(f"File download complete: {os.path.abspath(save_filename)}")