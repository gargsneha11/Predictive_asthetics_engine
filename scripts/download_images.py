from bing_image_downloader import downloader

# Categories you want images for
categories = [
    "aesthetic landscape",
    "minimalist interior design",
    "aesthetic outfits",
    "high quality portraits",
    "nature photography aesthetic",
    "food photography aesthetic",
    "architecture aesthetic"
]

# Folder to save dataset
output_folder = "../dataset"

for category in categories:
    print(f"Downloading: {category}")
    downloader.download(
        category,
        limit=5,           # number of images for each category
        output_dir=output_folder,
        adult_filter_off=True,
        force_replace=False,
        timeout=120
    )

print("Download Completed!")
