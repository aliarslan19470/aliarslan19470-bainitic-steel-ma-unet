#!/usr/bin/env bash
# Download the Aachen-Heerlen dataset (CC0) from figshare into data/raw/.
# Collection: https://springernature.figshare.com/collections/Aachen-Heerlen_Annotated_Steel_Microstructure_Dataset/5185004
# Files already downloaded completely are not downloaded again. Usage: bash download_data.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw/images
cd data/raw

get() {  # figshare file id, local name
  if [ -s "$2" ]; then echo "have $2"; return; fi
  echo "downloading $2"
  # write to a .part file and rename only when curl finished: an interrupted download is never
  # mistaken for a complete one
  curl -fL --retry 3 -C - -o "$2.part" "https://ndownloader.figshare.com/files/$1"
  mv "$2.part" "$2"
}
get 25214918 nature_scidata_heerlen_aachen_steel_annotations_polygon.csv   # expert polygons
get 25214912 nature_scidata_heerlen_aachen_steel_annotations_POI.csv       # expert points + agreement
get 25214927 nature_scidata_steel_metadata.csv                             # steel type, temperature
get 26094926 PNG.zip                                                       # images, 1.2 GB

if [ ! -f images/.unzipped ]; then  # marker written only after a complete unzip
  echo "unzipping images"
  rm -rf images && mkdir images
  unzip -q PNG.zip -d images
  touch images/.unzipped
fi
echo "images: $(find images -type f -iname '*.png' | wc -l)"
