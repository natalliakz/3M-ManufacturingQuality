"""
Generate synthetic manufacturing quality data for 3M demo.

Creates realistic data for product quality monitoring, defect tracking,
and production line analytics.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

np.random.seed(42)

# Configuration
N_PRODUCTS = 50
N_PRODUCTION_LINES = 15
N_QUALITY_RECORDS = 10000
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2026, 4, 1)

# 3M-relevant product categories
PRODUCT_CATEGORIES = [
    "Industrial Adhesives",
    "Abrasives",
    "Industrial Tapes",
    "Safety Equipment",
    "Filtration Products",
    "Electronic Materials",
]

FACILITIES = [
    {"name": "St. Paul, MN", "region": "North America", "capacity": 1200},
    {"name": "Austin, TX", "region": "North America", "capacity": 900},
    {"name": "Neuss, Germany", "region": "Europe", "capacity": 800},
    {"name": "Shanghai, China", "region": "Asia Pacific", "capacity": 1100},
    {"name": "Bangalore, India", "region": "Asia Pacific", "capacity": 700},
    {"name": "Sao Paulo, Brazil", "region": "Latin America", "capacity": 500},
]

DEFECT_TYPES = [
    "Dimensional Variance",
    "Surface Defect",
    "Adhesion Failure",
    "Material Contamination",
    "Color Deviation",
    "Tensile Strength",
    "Temperature Resistance",
    "Chemical Resistance",
]


def generate_products():
    """Generate product master data."""
    products = []
    for i in range(N_PRODUCTS):
        category = np.random.choice(PRODUCT_CATEGORIES)
        products.append({
            "product_id": f"3M-{i+1001:04d}",
            "product_name": f"{category.split()[0]} Product {chr(65 + i % 26)}{i // 26 + 1}",
            "category": category,
            "target_quality_score": np.random.uniform(95, 99),
            "unit_cost": np.random.uniform(5, 150),
            "specification_tolerance": np.random.uniform(0.01, 0.05),
        })
    return pd.DataFrame(products)


def generate_production_lines():
    """Generate production line data."""
    lines = []
    for i in range(N_PRODUCTION_LINES):
        facility = np.random.choice(FACILITIES)
        lines.append({
            "line_id": f"LINE-{i+101:03d}",
            "facility": facility["name"],
            "region": facility["region"],
            "capacity_units_per_hour": np.random.randint(100, 500),
            "age_years": np.random.randint(1, 20),
            "last_maintenance_days_ago": np.random.randint(1, 180),
            "automation_level": np.random.choice(["Manual", "Semi-Automated", "Fully Automated"]),
            "shift_count": np.random.choice([1, 2, 3]),
        })
    return pd.DataFrame(lines)


def generate_quality_records(products_df, lines_df):
    """Generate quality inspection records."""
    records = []
    date_range = (END_DATE - START_DATE).days

    for _ in range(N_QUALITY_RECORDS):
        product = products_df.sample(1).iloc[0]
        line = lines_df.sample(1).iloc[0]
        record_date = START_DATE + timedelta(days=np.random.randint(0, date_range))

        # Base quality influenced by line age, automation, and maintenance
        base_quality = 92
        if line["automation_level"] == "Fully Automated":
            base_quality += 3
        elif line["automation_level"] == "Semi-Automated":
            base_quality += 1

        base_quality -= line["age_years"] * 0.15
        base_quality -= min(line["last_maintenance_days_ago"] / 100, 3)

        # Add random variation
        quality_score = base_quality + np.random.normal(0, 2)
        quality_score = np.clip(quality_score, 70, 100)

        # Determine if passed inspection
        passed = quality_score >= product["target_quality_score"] - 2

        # Defects (more likely with lower quality)
        defect_probability = max(0, (95 - quality_score) / 100)
        has_defect = np.random.random() < defect_probability
        defect_type = np.random.choice(DEFECT_TYPES) if has_defect else None
        defect_severity = np.random.choice(["Minor", "Major", "Critical"]) if has_defect else None

        # Production metrics
        batch_size = np.random.randint(500, 5000)
        cycle_time_minutes = np.random.uniform(30, 180)
        scrap_rate = np.random.uniform(0.01, 0.08) if has_defect else np.random.uniform(0.005, 0.03)

        records.append({
            "record_id": f"QR-{len(records)+1:06d}",
            "date": record_date.strftime("%Y-%m-%d"),
            "product_id": product["product_id"],
            "product_name": product["product_name"],
            "category": product["category"],
            "line_id": line["line_id"],
            "facility": line["facility"],
            "region": line["region"],
            "automation_level": line["automation_level"],
            "quality_score": round(quality_score, 2),
            "target_score": round(product["target_quality_score"], 2),
            "passed_inspection": passed,
            "has_defect": has_defect,
            "defect_type": defect_type,
            "defect_severity": defect_severity,
            "batch_size": batch_size,
            "cycle_time_minutes": round(cycle_time_minutes, 1),
            "scrap_rate": round(scrap_rate, 4),
            "temperature_celsius": round(np.random.uniform(18, 28), 1),
            "humidity_percent": round(np.random.uniform(35, 65), 1),
            "operator_shift": np.random.choice([1, 2, 3]),
        })

    return pd.DataFrame(records)


def generate_daily_production(quality_df):
    """Generate daily production summary."""
    daily = quality_df.groupby(["date", "facility", "category"]).agg({
        "batch_size": "sum",
        "quality_score": "mean",
        "passed_inspection": "mean",
        "has_defect": "mean",
        "scrap_rate": "mean",
        "cycle_time_minutes": "mean",
    }).reset_index()

    daily.columns = [
        "date", "facility", "category", "total_units",
        "avg_quality_score", "pass_rate", "defect_rate",
        "avg_scrap_rate", "avg_cycle_time"
    ]

    daily["avg_quality_score"] = daily["avg_quality_score"].round(2)
    daily["pass_rate"] = (daily["pass_rate"] * 100).round(1)
    daily["defect_rate"] = (daily["defect_rate"] * 100).round(1)
    daily["avg_scrap_rate"] = (daily["avg_scrap_rate"] * 100).round(2)
    daily["avg_cycle_time"] = daily["avg_cycle_time"].round(1)

    return daily


if __name__ == "__main__":
    output_dir = Path(__file__).parent

    print("Generating products...")
    products = generate_products()
    products.to_csv(output_dir / "products.csv", index=False)
    print(f"  Created {len(products)} products")

    print("Generating production lines...")
    lines = generate_production_lines()
    lines.to_csv(output_dir / "production_lines.csv", index=False)
    print(f"  Created {len(lines)} production lines")

    print("Generating quality records...")
    quality = generate_quality_records(products, lines)
    quality.to_csv(output_dir / "quality_records.csv", index=False)
    print(f"  Created {len(quality)} quality records")

    print("Generating daily production summary...")
    daily = generate_daily_production(quality)
    daily.to_csv(output_dir / "daily_production.csv", index=False)
    print(f"  Created {len(daily)} daily records")

    print("\nData generation complete!")
