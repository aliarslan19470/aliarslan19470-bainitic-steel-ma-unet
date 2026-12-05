#!/usr/bin/env bash
# Download the Aachen-Heerlen dataset (CC0) from figshare into data/raw/.
# Collection: https://springernature.figshare.com/collections/Aachen-Heerlen_Annotated_Steel_Microstructure_Dataset/5185004
# Files already present are not downloaded again. Usage: bash download_data.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw/images
cd data/raw

get() {  # figshare file id, local name
  if [ -s "$2" ]; then echo "have $2"; else echo "downloading $2"; curl -fL --retry 3 -o "$2" "https://ndownloader.figshare.com/files/$1"; fi
}
get 25214918 nature_scidata_heerlen_aachen_steel_annotations_polygon.csv   # expert polygons
get 25214912 nature_scidata_heerlen_aachen_steel_annotations_POI.csv       # expert points + agreement
get 25214927 nature_scidata_steel_metadata.csv                             # steel type, temperature
get 26094926 PNG.zip                                                       # images, 1.2 GB

if [ -z "$(ls -A images)" ]; then
  echo "unzipping images"
  unzip -q PNG.zip -d images
fi
echo "images: $(find images -type f -iname '*.png' | wc -l)"
