#!/usr/bin/env python3
import os
import sys
import json
import math
import time
import zipfile
import argparse
import logging
import re
import shutil
from typing import Dict, Tuple, Optional, List

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import geopandas as gpd
from shapely.geometry import box
import rasterio
from rasterio.mask import mask
from rasterio.merge import merge as rio_merge
import numpy as np

# Optional deps used for contours
# pip install scikit-image pandas
from skimage import measure
from shapely.geometry import LineString
import pandas as pd


USGS_TNM_URL = "https://tnmaccess.nationalmap.gov/api/v1/products"


def setup_logger(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def setup_session(max_retries: int = 3, timeout: int = 60) -> requests.Session:
    session = requests.Session()
    retry_strategy = Retry(
        total=max_retries,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "POST"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "USGS-3DEP-AOI-Downloader/1.0"})
    session.request = lambda method, url, **kwargs: requests.Session.request(
        session, method, url, timeout=timeout, **kwargs
    )
    return session


def read_aoi(aoi_path: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(aoi_path)
    if gdf.empty:
        raise ValueError("AOI file contains no features")
    if gdf.crs is None:
        logging.warning("AOI has no CRS; assuming EPSG:4326")
        gdf.set_crs(epsg=4326, inplace=True)
    gdf = gdf[gdf.geometry.notnull()]
    if gdf.empty:
        raise ValueError("AOI has no valid geometries")
    # Return individual polygons (no dissolve) to process each separately
    return gdf.reset_index(drop=True)


def aoi_bounds_wgs84(aoi_gdf: gpd.GeoDataFrame) -> Tuple[float, float, float, float]:
    """Get bounds for entire GeoDataFrame (total extent)."""
    if aoi_gdf.crs.to_epsg() != 4326:
        aoi_wgs84 = aoi_gdf.to_crs(epsg=4326)
    else:
        aoi_wgs84 = aoi_gdf
    minx, miny, maxx, maxy = aoi_wgs84.total_bounds
    return (float(minx), float(miny), float(maxx), float(maxy))


def _single_geometry_bounds_wgs84(geometry, crs) -> Tuple[float, float, float, float]:
    """Get bounds for a single geometry."""
    if crs.to_epsg() != 4326:
        geom_wgs84 = gpd.GeoSeries([geometry], crs=crs).to_crs(epsg=4326)[0]
    else:
        geom_wgs84 = geometry
    minx, miny, maxx, maxy = geom_wgs84.bounds
    return (float(minx), float(miny), float(maxx), float(maxy))


def query_tnm_for_dems(session: requests.Session, aoi_bounds: Tuple[float, float, float, float]) -> List[Dict]:
    minx, miny, maxx, maxy = aoi_bounds
    params = {
        "bbox": f"{minx},{miny},{maxx},{maxy}",
        "prodFormats": "IMG,GeoTIFF",
        "outputFormat": "JSON",
        "max": 100,
    }
    logging.info("Querying USGS TNM for DEM products...")
    resp = session.get(USGS_TNM_URL, params=params)
    resp.raise_for_status()
    data = resp.json()
    return data.get("items", [])


def _filter_and_categorize_dems(items: List[Dict]) -> Dict[str, List[Dict]]:
    dem_categories = {
        "1m_processed": [],
        "1m_original": [],
        "1/9_arc": [],
        "1/3_arc": [],
        "1_arc": [],
        "other": [],
    }
    for item in items:
        title = (item.get("title") or "").lower()

        # skip obvious non-elevation
        if any(k in title for k in ["quadrangle", "1:100000", "1:24000", "1:250000", "map series"]):
            continue

        if not any(k in title for k in ["elevation", "dem", "3dep", "arc second", "meter", "lidar", "ned", "digital elevation", "usgs", "topo", "dtm"]):
            continue

        if any(k in title for k in ["original project resolution", "project resolution", "original resolution", "native resolution", "source resolution"]):
            dem_categories["1m_original"].append(item)
            continue

        if any(k in title for k in ["1 meter", "1m", "1-meter", "1meter", "one meter", "1_meter", "1m_", "_1m", "1meter_", "_1meter", "onemeter"]):
            dem_categories["1m_processed"].append(item)
        elif any(k in title for k in ["1/9 arc", "19 arc", "1_9_arc"]):
            dem_categories["1/9_arc"].append(item)
        elif any(k in title for k in ["1/3 arc", "13 arc", "1_3_arc"]):
            dem_categories["1/3_arc"].append(item)
        elif any(k in title for k in ["1 arc", " 1arc", "_1arc"]):
            dem_categories["1_arc"].append(item)
        else:
            dem_categories["other"].append(item)
    return dem_categories


def _sanitize_filename_component(name: Optional[str], fallback: str) -> str:
    if not name:
        name = fallback
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return sanitized or fallback


def _item_bbox_geometry(item: Dict) -> Optional[box]:
    bbox = item.get("boundingBox")
    if not bbox:
        return None
    try:
        minx = float(bbox["minX"])
        miny = float(bbox["minY"])
        maxx = float(bbox["maxX"])
        maxy = float(bbox["maxY"])
    except Exception:
        return None
    return box(minx, miny, maxx, maxy)


def _find_covering_tiles(items: List[Dict], target_geom) -> List[Dict]:
    """Return all tiles whose bounding boxes intersect the target geometry."""
    selected = []
    for item in items:
        geom = _item_bbox_geometry(item)
        if geom is None:
            continue
        if not geom.intersects(target_geom):
            continue
        logging.debug(
            "Tile intersects AOI: %s | bbox=%s",
            item.get("title", "<unknown>"),
            item.get("boundingBox"),
        )
        selected.append(item)
    return selected


def _select_covering_dems(dem_categories: Dict[str, List[Dict]], target_geom) -> Tuple[List[Dict], str]:
    # Priority: processed 1m > 1/9 arc > 1/3 arc > 1 arc > other > original 1m
    order = ["1m_processed", "1/9_arc", "1/3_arc", "1_arc", "other", "1m_original"]
    res_name = {
        "1m_processed": "1 meter (processed)",
        "1m_original": "1 meter (original)",
        "1/9_arc": "1/9 arc-second (~3m)",
        "1/3_arc": "1/3 arc-second (~10m)",
        "1_arc": "1 arc-second (~30m)",
        "other": "Other",
    }
    for cat in order:
        items = dem_categories.get(cat, [])
        if not items:
            continue
        covering = _find_covering_tiles(items, target_geom)
        if covering:
            logging.debug(
                "Selected %d tile(s) from category '%s' for full coverage",
                len(covering),
                cat,
            )
            return covering, res_name[cat]
        logging.debug(
            "Category '%s' did not fully cover AOI (tiles evaluated: %d)",
            cat,
            len(items),
        )
    raise RuntimeError("No DEM tiles found that fully cover the AOI")


def download_file(session: requests.Session, url: str, out_path: str) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    logging.info(f"Downloading: {url}")
    with session.get(url, stream=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        chunk = 8192
        with open(out_path, "wb") as f:
            for c in r.iter_content(chunk_size=chunk):
                if c:
                    f.write(c)
                    done += len(c)
                    if total and done // (chunk * 100) != (done - len(c)) // (chunk * 100):
                        logging.debug(f"Download progress: {done * 100 / total:.1f}%")
    logging.info(f"Saved: {out_path}")
    return out_path


def extract_zip(zip_path: str, extract_to: str) -> str:
    os.makedirs(extract_to, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    logging.info(f"Extracted ZIP to: {extract_to}")
    return extract_to


def _find_dem_file(search_dir: str) -> Optional[str]:
    candidates = []
    for root, _, files in os.walk(search_dir):
        for fn in files:
            lf = fn.lower()
            if lf.endswith((".tif", ".tiff", ".img")):
                candidates.append(os.path.join(root, fn))
    if not candidates:
        return None
    # Prefer GeoTIFF
    for ext in (".tif", ".tiff"):
        for p in candidates:
            if p.lower().endswith(ext):
                return p
    return candidates[0]


def _download_and_prepare_dem_tile(
    session: requests.Session, download_url: str, tile_dir: str, base_name: str
) -> str:
    os.makedirs(tile_dir, exist_ok=True)

    lower = download_url.lower()
    if lower.endswith(".img"):
        dl_path = os.path.join(tile_dir, f"{base_name}.img")
        is_zip = False
    elif lower.endswith(".tif") or lower.endswith(".tiff"):
        dl_path = os.path.join(tile_dir, f"{base_name}.tif")
        is_zip = False
    else:
        dl_path = os.path.join(tile_dir, f"{base_name}.zip")
        is_zip = True

    download_file(session, download_url, dl_path)

    if is_zip:
        extract_zip(dl_path, tile_dir)
        dem_path = _find_dem_file(tile_dir)
        if dem_path is None:
            raise RuntimeError("No DEM file found after extraction")
    else:
        dem_path = dl_path

    if dem_path.lower().endswith(".img"):
        dem_path = convert_img_to_tiff(dem_path, tile_dir)

    return dem_path


def convert_img_to_tiff(img_path: str, out_dir: str) -> str:
    tiff_path = os.path.join(out_dir, "usgs_dem.tif")
    with rasterio.open(img_path) as src:
        profile = src.profile.copy()
        profile.update(driver="GTiff", compress="lzw")
        with rasterio.open(tiff_path, "w", **profile) as dst:
            dst.write(src.read())
    logging.info(f"Converted IMG -> TIFF: {tiff_path}")
    return tiff_path


def convert_dem_to_feet(in_dem: str, out_dir: str) -> str:
    out_path = os.path.join(out_dir, "usgs_dem_feet.tif")
    with rasterio.open(in_dem) as src:
        data = src.read(1)
        profile = src.profile.copy()

        # Convert to float32 for safe scaling
        data = data.astype(np.float32, copy=False)
        nodata = src.nodata if src.nodata is not None else -9999.0
        data[data == src.nodata] = np.nan if src.nodata is not None else data[data == src.nodata]

        # meters -> feet
        data_ft = data * 3.28084
        if np.isnan(data_ft).any():
            data_ft = np.where(np.isnan(data_ft), -9999.0, data_ft)
            profile["nodata"] = -9999.0
        else:
            # Preserve nodata if original had it and not NaN-based
            if src.nodata is not None:
                profile["nodata"] = src.nodata * 3.28084 if src.nodata != -9999 else -9999.0

        profile.update(dtype=rasterio.float32, driver="GTiff", compress="lzw")
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(data_ft.astype(np.float32), 1)

    logging.info(f"Converted DEM to feet: {out_path}")
    return out_path


def mosaic_rasters(raster_paths: List[str], out_path: str) -> str:
    if not raster_paths:
        raise ValueError("No rasters provided for mosaicking")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if len(raster_paths) == 1:
        shutil.copy2(raster_paths[0], out_path)
        logging.info(f"Single DEM tile covers AOI; copied to mosaic: {out_path}")
        return out_path

    datasets = [rasterio.open(p) for p in raster_paths]
    try:
        mosaic, transform = rio_merge(datasets)
        meta = datasets[0].meta.copy()
    finally:
        for ds in datasets:
            ds.close()

    meta.update(
        {
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": transform,
            "compress": "lzw",
            "count": mosaic.shape[0],
        }
    )

    with rasterio.open(out_path, "w", **meta) as dest:
        dest.write(mosaic)

    logging.info(f"Mosaicked {len(raster_paths)} DEM tiles -> {out_path}")
    return out_path


def clip_raster_to_aoi(raster_path: str, aoi_gdf: gpd.GeoDataFrame, out_path: str) -> str:
    with rasterio.open(raster_path) as src:
        aoi = aoi_gdf if aoi_gdf.crs == src.crs else aoi_gdf.to_crs(src.crs)
        geoms = aoi.geometry.values
        out_image, out_transform = mask(src, geoms, crop=True)
        out_meta = src.meta.copy()
        out_meta.update({
            "driver": "GTiff",
            "height": out_image.shape[1],
            "width": out_image.shape[2],
            "transform": out_transform,
            "compress": "lzw"
        })
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with rasterio.open(out_path, "w", **out_meta) as dest:
            dest.write(out_image)
    logging.info(f"Clipped DEM: {out_path}")
    return out_path


def dem_to_contours(dem_path: str, out_path: str, interval_feet: float) -> bool:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    logging.info(f"Generating contours every {interval_feet} ft from {dem_path}")
    with rasterio.open(dem_path) as src:
        elev = src.read(1).astype(np.float32)
        transform = src.transform
        crs = src.crs
        if src.nodata is not None:
            elev = np.where(elev == src.nodata, np.nan, elev)

        valid = elev[~np.isnan(elev)]
        if valid.size == 0:
            logging.error("No valid elevation data in DEM")
            return False

        min_e = float(np.nanmin(valid))
        max_e = float(np.nanmax(valid))
        start = math.ceil(min_e / interval_feet) * interval_feet
        end = math.floor(max_e / interval_feet) * interval_feet
        levels = np.arange(start, end + interval_feet, interval_feet)
        if len(levels) == 0:
            logging.warning("No contour levels created for given interval")
            return False

        lines = []
        zvals = []
        for lvl in levels:
            try:
                # skimage uses pixel space; we map to geospatial via transform
                contours = measure.find_contours(elev, lvl)
                for c in contours:
                    if len(c) < 2:
                        continue
                    coords = [rasterio.transform.xy(transform, r, c_) for r, c_ in c]
                    lines.append(LineString(coords))
                    zvals.append(float(lvl))
            except Exception as e:
                logging.debug(f"Contour level {lvl} failed: {e}")

        if not lines:
            logging.warning("No contours generated")
            return False

        gdf = gpd.GeoDataFrame({"elevation": zvals, "interval": interval_feet, "geometry": lines}, crs=crs)
        gdf.to_file(out_path)
    logging.info(f"Wrote contours: {out_path}")
    return True


def _get_polygon_identifier(row, idx: int) -> str:
    """Get a unique identifier for a polygon, preferring ID/name columns if available."""
    # Try common ID/name column names
    for col in ["id", "ID", "name", "Name", "NAME", "FID", "objectid", "OBJECTID"]:
        if col in row.index:
            val = str(row[col])
            if val and val != "None":
                return val
    # Fall back to index
    return f"polygon_{idx}"


def main():
    parser = argparse.ArgumentParser(description="USGS 3DEP DEM downloader: AOI-based, clip, feet, 1-ft contours")
    parser.add_argument("--aoi", required=True, help="Path to AOI vector file (e.g., Shapefile/GeoJSON/GeoPackage)")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--interval", type=float, default=1.0, help="Contour interval in feet (default: 1)")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    setup_logger(args.verbose)
    session = setup_session()

    aoi_gdf = read_aoi(args.aoi)
    num_polygons = len(aoi_gdf)
    logging.info(f"Found {num_polygons} AOI polygon(s) to process")

    os.makedirs(args.out, exist_ok=True)

    for idx, row in aoi_gdf.iterrows():
        polygon_id = _get_polygon_identifier(row, idx)
        logging.info(f"\n{'='*60}")
        logging.info(f"Processing polygon {idx + 1}/{num_polygons}: {polygon_id}")
        logging.info(f"{'='*60}")

        single_polygon_gdf = gpd.GeoDataFrame({"geometry": [row.geometry]}, crs=aoi_gdf.crs)
        polygon_geom_wgs84 = single_polygon_gdf.to_crs(epsg=4326).geometry.iloc[0]

        bounds = _single_geometry_bounds_wgs84(row.geometry, aoi_gdf.crs)
        logging.info(f"Polygon bounds (WGS84): {bounds}")

        items = query_tnm_for_dems(session, bounds)
        if not items:
            logging.warning(f"No USGS DEM products found for polygon {polygon_id}, skipping")
            continue

        cats = _filter_and_categorize_dems(items)
        try:
            selected_items, desc = _select_covering_dems(cats, polygon_geom_wgs84)
        except RuntimeError as exc:
            logging.warning(f"{exc} for polygon {polygon_id}, skipping")
            continue

        logging.info(
            f"Selected {len(selected_items)} {desc} DEM tile(s) for polygon {polygon_id}"
        )

        polygon_out_dir = os.path.join(args.out, polygon_id)
        os.makedirs(polygon_out_dir, exist_ok=True)

        tile_paths: List[str] = []
        for tile_idx, item in enumerate(selected_items):
            download_url = item.get("downloadURL") or (item.get("urls") or {}).get("downloadURL")
            if not download_url:
                logging.error(
                    f"No download URL in selected item '{item.get('title', 'N/A')}', skipping tile"
                )
                continue

            tile_folder_name = _sanitize_filename_component(item.get("title"), f"tile_{tile_idx}")
            tile_dir = os.path.join(polygon_out_dir, tile_folder_name)

            try:
                tile_path = _download_and_prepare_dem_tile(
                    session, download_url, tile_dir, f"tile_{tile_idx}"
                )
            except Exception as exc:
                logging.error(f"Failed to prepare DEM tile '{tile_folder_name}': {exc}")
                continue

            tile_paths.append(tile_path)

        if not tile_paths:
            logging.warning(f"No DEM tiles downloaded for polygon {polygon_id}, skipping")
            continue

        mosaic_path = os.path.join(polygon_out_dir, "usgs_dem_mosaic_meters.tif")
        try:
            mosaic_rasters(tile_paths, mosaic_path)
        except Exception as exc:
            logging.error(f"Failed to mosaic DEM tiles for polygon {polygon_id}: {exc}")
            continue

        dem_clipped_meters = os.path.join(polygon_out_dir, "usgs_dem_clipped_meters.tif")
        try:
            clip_raster_to_aoi(mosaic_path, single_polygon_gdf, dem_clipped_meters)
        except Exception as exc:
            logging.error(f"Failed to clip DEM mosaic for polygon {polygon_id}: {exc}")
            continue

        dem_feet = convert_dem_to_feet(dem_clipped_meters, polygon_out_dir)

        contours_path = os.path.join(polygon_out_dir, f"contours_{int(args.interval)}ft.shp")
        ok = dem_to_contours(dem_feet, contours_path, args.interval)
        if not ok:
            logging.warning(f"Contour generation did not produce output for polygon {polygon_id}")

        logging.info(f"Completed processing polygon {polygon_id}")

    logging.info(f"\nDone. Processed {num_polygons} polygon(s).")


if __name__ == "__main__":
    main()