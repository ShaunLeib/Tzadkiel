"""
CBO data connector.

Sources:
  - GitHub: https://github.com/US-CBO/eval-projections
    Structured CSVs of CBO budget projections vs actuals (1984-present).
    Covers deficits, debt, outlays, revenues, and projection accuracy.

  - CBO website: https://www.cbo.gov/data/budget-economic-data
    Excel/CSV downloads for 10-year budget projections, long-term projections,
    historical budget data, economic projections, potential GDP, and more.
    URLs must be provided manually (page requires a browser to navigate).
"""
import io
import json
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import BaseConnector, Document

GITHUB_RAW = "https://raw.githubusercontent.com/US-CBO/eval-projections/main"

GITHUB_DATASETS = {
    # Input data
    "baselines":        f"{GITHUB_RAW}/input_data/baselines.csv",
    "actuals":          f"{GITHUB_RAW}/input_data/actuals.csv",
    "baseline_changes": f"{GITHUB_RAW}/input_data/baseline_changes.csv",
    "actual_gdp":       f"{GITHUB_RAW}/input_data/actual_GDP.csv",
    # Output data — projection accuracy
    "deficit_errors":   f"{GITHUB_RAW}/output_data/deficit_projection_errors.csv",
    "debt_errors":      f"{GITHUB_RAW}/output_data/debt_projection_errors.csv",
    "outlay_errors":    f"{GITHUB_RAW}/output_data/outlay_projection_errors.csv",
    "revenue_errors":   f"{GITHUB_RAW}/output_data/revenue_projection_errors.csv",
    # Output data — actuals as % of GDP
    "deficit_pct_gdp":  f"{GITHUB_RAW}/output_data/deficit_actuals_pct_GDP.csv",
    "debt_pct_gdp":     f"{GITHUB_RAW}/output_data/debt_actuals_pct_GDP.csv",
    "outlay_pct_gdp":   f"{GITHUB_RAW}/output_data/outlay_actuals_pct_GDP.csv",
    "revenue_pct_gdp":  f"{GITHUB_RAW}/output_data/revenue_actuals_pct_GDP.csv",
}

# Human-readable definitions for all known column values.
# These are embedded into documents so the LLM and retrieval system
# understand what each term means without external context.
COMPONENT_DEFS = {
    "outlay":  "Outlays are total federal spending — all money paid out by the government.",
    "revenue": "Revenues are total federal receipts — taxes and other income collected by the government.",
    "deficit": "The deficit is the gap between outlays and revenues. A positive number means spending exceeded revenue (deficit). A negative number means revenue exceeded spending (surplus).",
    "debt":    "Debt is the cumulative amount the federal government owes to the public — the total of all past deficits minus surpluses.",
}

CATEGORY_DEFS = {
    "Discretionary": "Discretionary spending is set each year by Congress through the annual appropriations process. It includes defense and nondefense programs.",
    "Mandatory":     "Mandatory spending is required by law without annual appropriation. It covers entitlement programs whose costs depend on eligibility rules and economic conditions.",
    "Net Interest":  "Net interest is the government's interest payments on the national debt minus interest income received.",
    "Individual Income Taxes":  "Taxes paid by individuals on wages, salaries, investment income, and other personal income.",
    "Payroll Taxes":            "Taxes withheld from wages to fund Social Security and Medicare (FICA taxes).",
    "Corporate Income Taxes":   "Taxes paid by corporations on their profits.",
    "Excise Taxes":             "Taxes on specific goods like gasoline, tobacco, and alcohol.",
    "Estate and Gift Taxes":    "Taxes on transfers of wealth through inheritance or gifts above exemption thresholds.",
    "Customs Duties":           "Tariffs collected on imported goods.",
    "Miscellaneous Receipts":   "All other federal revenues not classified elsewhere.",
}

SUBCATEGORY_DEFS = {
    "Defense Discretionary":    "Annual appropriations for the Department of Defense and related national security agencies.",
    "Nondefense Discretionary": "Annual appropriations for all other federal agencies — education, transportation, science, housing, etc.",
    "Total Discretionary":      "Sum of defense and nondefense discretionary spending.",
    "Social Security":          "Federal old-age, survivors, and disability insurance — the largest single mandatory spending program.",
    "Medicare":                 "Federal health insurance for Americans 65 and older and certain disabled individuals.",
    "Medicaid":                 "Joint federal-state health coverage for low-income individuals and families.",
    "Other Mandatory":          "All other legally required spending — food stamps (SNAP), federal employee retirement, unemployment insurance, etc.",
    "Total Mandatory":          "Sum of all mandatory spending programs.",
    "Fannie Freddie":           "Subsidy costs or receipts from Fannie Mae and Freddie Mac, the government-sponsored mortgage enterprises.",
    "Student Loan Foregiveness": "Estimated budgetary cost of student loan forgiveness programs.",
}

CHANGE_CATEGORY_DEFS = {
    "Legislative": "Changes caused by new laws enacted by Congress — the direct budget impact of legislation.",
    "Economic":    "Changes caused by shifting economic conditions (GDP growth, unemployment, inflation) that affect tax revenues and benefit payments without any new legislation.",
    "Technical":   "Changes caused by revised technical assumptions or new data about how existing programs operate — not economic conditions or new laws.",
}

# Known CBO budget-economic-data Excel download URLs.
# Add entries when new releases are published at:
# https://www.cbo.gov/data/budget-economic-data
CBO_EXCEL_DATASETS: list[dict] = [
    # Example format:
    # {
    #   "name": "10-Year Budget Projections (Jan 2025)",
    #   "url": "https://www.cbo.gov/system/files/2025-01/51118-2025-01-Budget-Projections.xlsx",
    #   "date": "2025-01-01",
    #   "doc_type": "budget_projection",
    # },
]


def _fmt(value, unit="B") -> str:
    """Format a dollar value with sign and unit."""
    if pd.isna(value):
        return "N/A"
    return f"${value:,.1f}{unit}"


def _indent(text: str, spaces: int = 4) -> str:
    pad = " " * spaces
    return "\n".join(pad + line for line in text.splitlines())


class CBOConnector(BaseConnector):
    """
    Fetches CBO budget and economic data from:
      1. The US-CBO/eval-projections GitHub repo (CSV, always available)
      2. CBO Excel downloads from budget-economic-data (if URLs are configured)
    """

    source_name = "cbo"

    def __init__(self, raw_data_dir: Path):
        super().__init__(raw_data_dir)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "predictive-policy-agent/1.0"})

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def _fetch_csv(self, url: str) -> pd.DataFrame:
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        return pd.read_csv(io.StringIO(resp.text))

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def _fetch_excel(self, url: str) -> dict[str, pd.DataFrame]:
        resp = self.session.get(url, timeout=60)
        resp.raise_for_status()
        return pd.read_excel(io.BytesIO(resp.content), sheet_name=None)

    def _cache_path(self, name: str) -> Path:
        return self.raw_data_dir / f"{name}.json"

    def _load_cache(self, name: str) -> Optional[list[dict]]:
        path = self._cache_path(name)
        if path.exists():
            return json.loads(path.read_text()).get("docs")
        return None

    def _save_cache(self, name: str, docs: list[dict]):
        self._cache_path(name).write_text(
            json.dumps({"docs": docs}, indent=2)
        )

    # ------------------------------------------------------------------
    # actuals.csv → Documents
    # One Document per fiscal year. Full component × category × subcategory
    # breakdown with definitions so the LLM knows what each line means.
    # ------------------------------------------------------------------
    def _actuals_to_docs(self, df: pd.DataFrame) -> List[Document]:
        docs = []
        for year, ydf in df.groupby("fiscal_year"):
            lines = [
                f"US Federal Budget — Actual Outcomes for Fiscal Year {int(year)}",
                "",
                "These are the amounts actually collected and spent by the US federal "
                "government in this fiscal year (October 1 through September 30).",
                "",
            ]

            for component in ["outlay", "revenue", "deficit", "debt"]:
                cdf = ydf[ydf["component"] == component]
                if cdf.empty:
                    continue

                total_row = cdf[(cdf["category"] == "Total") & (cdf["subcategory"] == "Total")]
                total_val = _fmt(total_row["actual_value"].values[0]) if not total_row.empty else "N/A"

                lines.append(f"{component.upper()} — Total: {total_val}")
                lines.append(f"  Definition: {COMPONENT_DEFS.get(component, '')}")

                # Show each category (skip Total since it's the header)
                for cat in sorted(cdf["category"].unique()):
                    if cat == "Total":
                        continue

                    # Revenue uses category == subcategory (leaf node, no separate Total row)
                    # Outlays use a separate subcategory == "Total" row for the category sum
                    cat_rows = cdf[(cdf["category"] == cat) & (cdf["subcategory"] == "Total")]
                    if cat_rows.empty:
                        cat_rows = cdf[(cdf["category"] == cat) & (cdf["subcategory"] == cat)]
                    cat_val = _fmt(cat_rows["actual_value"].values[0]) if not cat_rows.empty else ""
                    cat_def = CATEGORY_DEFS.get(cat, SUBCATEGORY_DEFS.get(cat, ""))
                    cat_label = f"  {cat}: {cat_val}"
                    if cat_def:
                        cat_label += f" — {cat_def}"
                    lines.append(cat_label)

                    # Show subcategories only where they add detail beyond the category row
                    sub_rows = cdf[
                        (cdf["category"] == cat) &
                        (cdf["subcategory"] != "Total") &
                        (cdf["subcategory"] != cat)
                    ]
                    for _, row in sub_rows.iterrows():
                        sub = row["subcategory"]
                        sub_def = SUBCATEGORY_DEFS.get(sub, "")
                        sub_note = f" ({sub_def})" if sub_def else ""
                        lines.append(f"    {sub}: {_fmt(row['actual_value'])}{sub_note}")

                lines.append("")

            content = "\n".join(lines)
            docs.append(Document(
                content=content,
                source="https://github.com/US-CBO/eval-projections",
                title=f"CBO Actual Budget Outcomes — FY{int(year)}",
                date=f"{int(year)}-09-30",
                domain="economic",
                doc_type="budget_actuals",
                metadata={"fiscal_year": int(year), "dataset": "actuals"},
            ))
        return docs

    # ------------------------------------------------------------------
    # baselines.csv → Documents
    # One Document per baseline date. Full projected breakdown for all
    # components across the 10-year window.
    # ------------------------------------------------------------------
    def _baselines_to_docs(self, df: pd.DataFrame) -> List[Document]:
        docs = []
        for date, bdf in df.groupby("baseline_date"):
            season = "Spring" if bdf["Spring_flag"].iloc[0] else "Winter/January"
            lines = [
                f"CBO Budget Baseline — Published {date} ({season})",
                "",
                "A CBO baseline is the agency's projection of future federal revenues, "
                "outlays, deficits, and debt assuming no changes to current law. "
                "It serves as the benchmark against which legislation is scored.",
                "",
            ]

            for component in ["outlay", "revenue", "deficit", "debt"]:
                cdf = bdf[bdf["component"] == component]
                if cdf.empty:
                    continue

                years = sorted(cdf["projected_fiscal_year"].unique())

                lines.append(f"{component.upper()}")
                lines.append(f"  {COMPONENT_DEFS.get(component, '')}")

                # Total row across years
                total_rows = cdf[
                    (cdf["category"] == "Total") & (cdf["subcategory"] == "Total")
                ].set_index("projected_fiscal_year")["value"]
                if not total_rows.empty:
                    year_str = "  Total projected: " + "  ".join(
                        f"FY{y}: {_fmt(total_rows.get(y, float('nan')))}"
                        for y in years
                    )
                    lines.append(year_str)

                # Category breakdowns
                for cat in sorted(cdf["category"].unique()):
                    if cat == "Total":
                        continue
                    # Revenue: category == subcategory (leaf), no separate Total row
                    cat_rows = cdf[
                        (cdf["category"] == cat) & (cdf["subcategory"] == "Total")
                    ].set_index("projected_fiscal_year")["value"]
                    if cat_rows.empty:
                        cat_rows = cdf[
                            (cdf["category"] == cat) & (cdf["subcategory"] == cat)
                        ].set_index("projected_fiscal_year")["value"]
                    if cat_rows.empty:
                        continue
                    cat_def_str = CATEGORY_DEFS.get(cat, SUBCATEGORY_DEFS.get(cat, ""))
                    cat_label = f"  {cat}"
                    if cat_def_str:
                        cat_label += f" — {cat_def_str}"
                    lines.append(f"{cat_label}:")
                    lines.append("    " + "  ".join(
                        f"FY{y}: {_fmt(cat_rows.get(y, float('nan')))}" for y in years
                    ))

                    # Subcategories
                    sub_cats = cdf[
                        (cdf["category"] == cat) &
                        (cdf["subcategory"] != "Total") &
                        (cdf["subcategory"] != cat)
                    ]
                    for sub, sdf in sub_cats.groupby("subcategory"):
                        sub_vals = sdf.set_index("projected_fiscal_year")["value"]
                        sub_def = f" ({SUBCATEGORY_DEFS[sub]})" if sub in SUBCATEGORY_DEFS else ""
                        lines.append(f"    {sub}{sub_def}:")
                        lines.append("      " + "  ".join(
                            f"FY{y}: {_fmt(sub_vals.get(y, float('nan')))}" for y in years
                        ))

                lines.append("")

            content = "\n".join(lines)
            docs.append(Document(
                content=content,
                source="https://github.com/US-CBO/eval-projections",
                title=f"CBO Budget Baseline — {date}",
                date=str(date),
                domain="economic",
                doc_type="budget_projection",
                metadata={"baseline_date": str(date), "season": season, "dataset": "baselines"},
            ))
        return docs

    # ------------------------------------------------------------------
    # baseline_changes.csv → Documents
    # One Document per change date. Grouped by change_category
    # (Legislative / Economic / Technical) so retrieval can distinguish
    # "what laws changed the deficit" from "what economic shifts did".
    # ------------------------------------------------------------------
    def _baseline_changes_to_docs(self, df: pd.DataFrame) -> List[Document]:
        docs = []
        for date, ddf in df.groupby("changes_baseline_date"):
            lines = [
                f"CBO Baseline Changes — Update Published {date}",
                "",
                "When CBO updates its baseline, it attributes changes to three causes: "
                "Legislative (new laws), Economic (changed economic conditions), "
                "and Technical (revised program assumptions).",
                "",
            ]

            for change_cat in ["Legislative", "Economic", "Technical"]:
                cdf = ddf[ddf["change_category"] == change_cat]
                if cdf.empty:
                    continue

                lines.append(f"{change_cat.upper()} CHANGES")
                lines.append(f"  {CHANGE_CATEGORY_DEFS.get(change_cat, '')}")

                for component in ["deficit", "outlay", "revenue"]:
                    compdf = cdf[cdf["component"] == component]
                    if compdf.empty:
                        continue

                    years = sorted(compdf["projected_fiscal_year"].unique())
                    total_rows = compdf[
                        (compdf["category"] == "Total") & (compdf["subcategory"] == "Total")
                    ].set_index("projected_fiscal_year")["value"]

                    if total_rows.empty:
                        continue

                    lines.append(f"  {component.capitalize()} impact (+ = increases {component}):")
                    lines.append("    " + "  ".join(
                        f"FY{y}: {_fmt(total_rows.get(y, float('nan')))}" for y in years
                    ))

                    # Category breakdown
                    for cat in sorted(compdf["category"].unique()):
                        if cat == "Total":
                            continue
                        cat_rows = compdf[
                            (compdf["category"] == cat) & (compdf["subcategory"] == "Total")
                        ].set_index("projected_fiscal_year")["value"]
                        if cat_rows.empty:
                            continue
                        lines.append(f"    {cat}:")
                        lines.append("      " + "  ".join(
                            f"FY{y}: {_fmt(cat_rows.get(y, float('nan')))}" for y in years
                        ))

                        # Subcategories
                        sub_cats = compdf[
                            (compdf["category"] == cat) &
                            (compdf["subcategory"] != "Total") &
                            (compdf["subcategory"] != cat)
                        ]
                        for sub, sdf in sub_cats.groupby("subcategory"):
                            sub_vals = sdf.set_index("projected_fiscal_year")["value"]
                            sub_def = f" ({SUBCATEGORY_DEFS[sub]})" if sub in SUBCATEGORY_DEFS else ""
                            lines.append(f"      {sub}{sub_def}:")
                            lines.append("        " + "  ".join(
                                f"FY{y}: {_fmt(sub_vals.get(y, float('nan')))}" for y in years
                            ))

                lines.append("")

            content = "\n".join(lines)
            docs.append(Document(
                content=content,
                source="https://github.com/US-CBO/eval-projections",
                title=f"CBO Baseline Changes — {date}",
                date=str(date),
                domain="economic",
                doc_type="baseline_change",
                metadata={"changes_date": str(date), "dataset": "baseline_changes"},
            ))
        return docs

    # ------------------------------------------------------------------
    # actual_gdp.csv → Document
    # Single document with the full GDP series. Used to normalise other
    # figures (e.g. "deficit was 5.3% of GDP in FY2020").
    # ------------------------------------------------------------------
    def _gdp_to_doc(self, df: pd.DataFrame) -> Document:
        lines = [
            "US Gross Domestic Product (GDP) — Annual Historical Series",
            "",
            "GDP measures the total market value of all goods and services produced "
            "in the US economy in a year. Federal budget figures are often expressed "
            "as a percentage of GDP to allow comparison across years of different "
            "economic size. Source: CBO/Bureau of Economic Analysis (BEA).",
            "",
        ]
        for _, row in df.sort_values("fiscal_year").iterrows():
            lines.append(f"  FY{int(row['fiscal_year'])}: {_fmt(row['GDP'])}")
        return Document(
            content="\n".join(lines),
            source="https://github.com/US-CBO/eval-projections",
            title="US Historical GDP — Annual Series",
            date=None,
            domain="economic",
            doc_type="economic_data",
            metadata={"dataset": "actual_gdp"},
        )

    # ------------------------------------------------------------------
    # *_projection_errors.csv → Documents
    # One Document per baseline date. Shows projected vs. actual with
    # error magnitude and % of GDP. Where subcategory data exists
    # (outlay, revenue) the full breakdown is included.
    # ------------------------------------------------------------------
    def _errors_to_docs(self, df: pd.DataFrame, component: str) -> List[Document]:
        docs = []
        component_def = COMPONENT_DEFS.get(component, "")

        for date, bdf in df.groupby("baseline_date"):
            season = "Spring" if bdf["Spring_flag"].iloc[0] else "Winter/January"
            lines = [
                f"CBO {component.capitalize()} Forecast Accuracy — Baseline {date} ({season})",
                "",
                f"This document shows how accurate CBO's {component} projections were "
                f"for each year it forecast from the {date} baseline. "
                f"{component_def}",
                "",
                "Columns: Projected | Actual | Error (projected minus actual) | Error as % of GDP",
                "A positive error means CBO over-projected; negative means under-projected.",
                "",
            ]

            # Get all subcategory levels present
            subcats = sorted(df["subcategory"].unique())

            for subcat in subcats:
                sdf = bdf[bdf["subcategory"] == subcat].sort_values("projected_fiscal_year")
                if sdf.empty:
                    continue

                sub_def = SUBCATEGORY_DEFS.get(subcat, "")
                sub_label = subcat if subcat != "Total" else f"Total {component.capitalize()}"
                if sub_def:
                    lines.append(f"{sub_label} — {sub_def}")
                else:
                    lines.append(sub_label)

                for _, row in sdf.iterrows():
                    fy = int(row["projected_fiscal_year"])
                    horizon = int(row["projected_year_number"])
                    proj = _fmt(row.get("adjusted_projection", row.get("value", float("nan"))))
                    actual = _fmt(row.get("actual_value", float("nan")))
                    error = _fmt(row.get("projection_error", float("nan")))
                    err_pct = row.get("projection_error_pct_GDP", float("nan"))
                    err_pct_str = f"{err_pct:+.2f}% of GDP" if not pd.isna(err_pct) else "N/A"
                    lines.append(
                        f"  FY{fy} (year {horizon} of forecast): "
                        f"projected {proj} | actual {actual} | "
                        f"error {error} | {err_pct_str}"
                    )
                lines.append("")

            content = "\n".join(lines)
            docs.append(Document(
                content=content,
                source="https://github.com/US-CBO/eval-projections",
                title=f"CBO {component.capitalize()} Forecast Accuracy — Baseline {date}",
                date=str(date),
                domain="economic",
                doc_type="projection_accuracy",
                metadata={
                    "baseline_date": str(date),
                    "component": component,
                    "dataset": f"{component}_errors",
                },
            ))
        return docs

    # ------------------------------------------------------------------
    # *_actuals_pct_GDP.csv → Documents
    # One Document per fiscal year showing actuals as % of GDP.
    # Provides normalised view for cross-year comparisons.
    # ------------------------------------------------------------------
    def _pct_gdp_to_docs(self, df: pd.DataFrame, component: str) -> List[Document]:
        docs = []
        component_def = COMPONENT_DEFS.get(component, "")
        for year, ydf in df.groupby("fiscal_year"):
            lines = [
                f"US Federal {component.capitalize()} as % of GDP — FY{int(year)}",
                "",
                f"{component_def} Expressing budget figures as a percentage of GDP "
                "allows meaningful comparison across years regardless of economic growth or inflation.",
                "",
            ]
            for _, row in ydf.sort_values("subcategory").iterrows():
                subcat = row["subcategory"]
                sub_def = SUBCATEGORY_DEFS.get(subcat, CATEGORY_DEFS.get(subcat, ""))
                note = f" ({sub_def})" if sub_def and subcat != "Total" else ""
                actual = _fmt(row.get("actual_value", float("nan")))
                gdp = _fmt(row.get("GDP", float("nan")))
                pct = row.get("actuals_pct_GDP", float("nan"))
                pct_str = f"{pct:.2f}% of GDP" if not pd.isna(pct) else "N/A"
                lines.append(f"  {subcat}{note}: {actual} ({pct_str}, GDP={gdp})")

            docs.append(Document(
                content="\n".join(lines),
                source="https://github.com/US-CBO/eval-projections",
                title=f"CBO {component.capitalize()} as % of GDP — FY{int(year)}",
                date=f"{int(year)}-09-30",
                domain="economic",
                doc_type="budget_actuals_pct_gdp",
                metadata={
                    "fiscal_year": int(year),
                    "component": component,
                    "dataset": f"{component}_pct_gdp",
                },
            ))
        return docs

    # ------------------------------------------------------------------
    # Excel datasets
    # ------------------------------------------------------------------
    def _excel_to_docs(self, sheets: dict[str, pd.DataFrame], meta: dict) -> List[Document]:
        docs = []
        for sheet_name, df in sheets.items():
            if df.empty:
                continue
            content = (
                f"{meta['name']} — Sheet: {sheet_name}\n\n"
                f"{df.to_string(index=False)}"
            )
            docs.append(Document(
                content=content,
                source=meta["url"],
                title=f"{meta['name']} — {sheet_name}",
                date=meta.get("date"),
                domain="economic",
                doc_type=meta.get("doc_type", "budget_data"),
                metadata={"sheet": sheet_name, "excel_dataset": meta["name"]},
            ))
        return docs

    # ------------------------------------------------------------------
    # Main fetch
    # ------------------------------------------------------------------
    def fetch(self, limit: Optional[int] = None) -> List[Document]:
        """
        Fetch all CBO data. `limit` caps the number of baseline dates
        processed from grouped datasets (None = all).

        Datasets fetched:
          - actuals: actual budget outcomes by year, full subcategory breakdown
          - baselines: CBO 10-year projections at each published baseline date
          - baseline_changes: what drove baseline shifts (Legislative/Economic/Technical)
          - actual_gdp: historical US GDP series
          - deficit/debt/outlay/revenue errors: projection accuracy vs. actuals
          - deficit/debt/outlay/revenue pct_gdp: actuals normalised to % of GDP
          - Excel datasets (if URLs configured in CBO_EXCEL_DATASETS)
        """
        documents: List[Document] = []

        jobs = [
            ("actuals",         lambda: self._actuals_to_docs(
                                    self._fetch_csv(GITHUB_DATASETS["actuals"]))),
            ("baselines",       lambda: self._baselines_to_docs(
                                    self._fetch_csv(GITHUB_DATASETS["baselines"]))),
            ("baseline_changes",lambda: self._baseline_changes_to_docs(
                                    self._fetch_csv(GITHUB_DATASETS["baseline_changes"]))),
            ("actual_gdp",      lambda: [self._gdp_to_doc(
                                    self._fetch_csv(GITHUB_DATASETS["actual_gdp"]))]),
            ("deficit_errors",  lambda: self._errors_to_docs(
                                    self._fetch_csv(GITHUB_DATASETS["deficit_errors"]), "deficit")),
            ("debt_errors",     lambda: self._errors_to_docs(
                                    self._fetch_csv(GITHUB_DATASETS["debt_errors"]), "debt")),
            ("outlay_errors",   lambda: self._errors_to_docs(
                                    self._fetch_csv(GITHUB_DATASETS["outlay_errors"]), "outlay")),
            ("revenue_errors",  lambda: self._errors_to_docs(
                                    self._fetch_csv(GITHUB_DATASETS["revenue_errors"]), "revenue")),
            ("deficit_pct_gdp", lambda: self._pct_gdp_to_docs(
                                    self._fetch_csv(GITHUB_DATASETS["deficit_pct_gdp"]), "deficit")),
            ("debt_pct_gdp",    lambda: self._pct_gdp_to_docs(
                                    self._fetch_csv(GITHUB_DATASETS["debt_pct_gdp"]), "debt")),
            ("outlay_pct_gdp",  lambda: self._pct_gdp_to_docs(
                                    self._fetch_csv(GITHUB_DATASETS["outlay_pct_gdp"]), "outlay")),
            ("revenue_pct_gdp", lambda: self._pct_gdp_to_docs(
                                    self._fetch_csv(GITHUB_DATASETS["revenue_pct_gdp"]), "revenue")),
        ]

        # Datasets where limit applies (grouped by baseline_date)
        limit_applies = {
            "baselines", "baseline_changes",
            "deficit_errors", "debt_errors", "outlay_errors", "revenue_errors",
        }

        for name, fetcher in jobs:
            cached = self._load_cache(name)
            if cached:
                self._log(f"Cache hit: {name} ({len(cached)} docs)")
                for entry in cached:
                    documents.append(Document(**entry))
            else:
                self._log(f"Fetching: {name}")
                try:
                    docs = fetcher()
                    if limit and name in limit_applies:
                        docs = docs[:limit]
                    documents.extend(docs)
                    self._save_cache(name, [
                        {
                            "content": d.content,
                            "source": d.source,
                            "title": d.title,
                            "date": d.date,
                            "domain": d.domain,
                            "doc_type": d.doc_type,
                            "metadata": d.metadata,
                        }
                        for d in docs
                    ])
                    self._log(f"  → {len(docs)} documents")
                except Exception as e:
                    self._log(f"Failed to fetch {name}: {e}")

        # Excel datasets
        for meta in CBO_EXCEL_DATASETS:
            cache_key = f"excel_{meta['name'].replace(' ', '_')}"
            cached = self._load_cache(cache_key)
            if cached:
                self._log(f"Cache hit: {cache_key}")
                for entry in cached:
                    documents.append(Document(**entry))
            else:
                self._log(f"Fetching Excel: {meta['name']}")
                try:
                    sheets = self._fetch_excel(meta["url"])
                    docs = self._excel_to_docs(sheets, meta)
                    documents.extend(docs)
                    self._save_cache(cache_key, [
                        {
                            "content": d.content, "source": d.source,
                            "title": d.title, "date": d.date,
                            "domain": d.domain, "doc_type": d.doc_type,
                            "metadata": d.metadata,
                        }
                        for d in docs
                    ])
                except Exception as e:
                    self._log(f"Failed to fetch Excel {meta['name']}: {e}")

        self._log(f"Total documents fetched: {len(documents)}")
        return documents
