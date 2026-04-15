"""
Manufacturing Quality Analytics Dashboard - Dash Application

Interactive dashboard for monitoring production quality, defect tracking,
and predictive quality analytics for manufacturing operations.

This project contains synthetic data created for demonstration purposes only.
"""

import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from pathlib import Path

# Initialize the Dash app with Bootstrap theme
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
app.title = "Manufacturing Quality Analytics"
server = app.server  # For deployment


# Load data
def load_data():
    """Load datasets."""
    data_path = Path(__file__).parent / "data"
    quality = pd.read_csv(data_path / "quality_records.csv")
    quality["date"] = pd.to_datetime(quality["date"])
    daily = pd.read_csv(data_path / "daily_production.csv")
    daily["date"] = pd.to_datetime(daily["date"])
    products = pd.read_csv(data_path / "products.csv")
    lines = pd.read_csv(data_path / "production_lines.csv")
    return quality, daily, products, lines


# Load model artifacts
def load_model():
    """Load trained model and preprocessors."""
    ml_path = Path(__file__).parent / "ml"
    model = joblib.load(ml_path / "defect_model.joblib")
    scaler = joblib.load(ml_path / "scaler.joblib")
    encoders = joblib.load(ml_path / "encoders.joblib")
    return model, scaler, encoders


quality_df, daily_df, products_df, lines_df = load_data()
model, scaler, encoders = load_model()

# Color scheme
COLORS = {
    "primary": "#FF0000",  # 3M Red
    "secondary": "#1E1E1E",
    "success": "#28a745",
    "warning": "#ffc107",
    "danger": "#dc3545",
    "light": "#f8f9fa",
}


# Helper functions
def create_kpi_card(title, value, icon, color="primary"):
    """Create a KPI card component."""
    return dbc.Card(
        dbc.CardBody([
            html.Div([
                html.I(className=f"fas fa-{icon} fa-2x", style={"color": COLORS.get(color, color)}),
            ], className="float-end"),
            html.H6(title, className="text-muted"),
            html.H3(value, className="mb-0"),
        ]),
        className="mb-3 shadow-sm",
    )


# Layout components
def create_overview_tab():
    """Create the Overview tab content."""
    # Calculate KPIs
    total_records = len(quality_df)
    avg_quality = quality_df["quality_score"].mean()
    pass_rate = quality_df["passed_inspection"].mean() * 100
    defect_rate = quality_df["has_defect"].mean() * 100

    return dbc.Container([
        dbc.Row([
            dbc.Col(create_kpi_card("Total Inspections", f"{total_records:,}", "clipboard-check", "primary"), md=3),
            dbc.Col(create_kpi_card("Avg Quality Score", f"{avg_quality:.1f}", "star", "success"), md=3),
            dbc.Col(create_kpi_card("Pass Rate", f"{pass_rate:.1f}%", "check-circle", "success"), md=3),
            dbc.Col(create_kpi_card("Defect Rate", f"{defect_rate:.1f}%", "exclamation-triangle", "warning"), md=3),
        ], className="mb-4"),

        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Quality Score Trend"),
                    dbc.CardBody(dcc.Graph(id="quality-trend-chart")),
                ])
            ], md=8),
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Quality by Category"),
                    dbc.CardBody(dcc.Graph(id="category-quality-chart")),
                ])
            ], md=4),
        ], className="mb-4"),

        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Defects by Type"),
                    dbc.CardBody(dcc.Graph(id="defect-type-chart")),
                ])
            ], md=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Facility Performance"),
                    dbc.CardBody(dcc.Graph(id="facility-chart")),
                ])
            ], md=6),
        ]),
    ], fluid=True)


def create_analysis_tab():
    """Create the Analysis tab content."""
    return dbc.Container([
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Filters"),
                    dbc.CardBody([
                        html.Label("Facility"),
                        dcc.Dropdown(
                            id="facility-filter",
                            options=[{"label": "All Facilities", "value": "all"}] +
                                    [{"label": f, "value": f} for f in quality_df["facility"].unique()],
                            value="all",
                            className="mb-3",
                        ),
                        html.Label("Category"),
                        dcc.Dropdown(
                            id="category-filter",
                            options=[{"label": "All Categories", "value": "all"}] +
                                    [{"label": c, "value": c} for c in quality_df["category"].unique()],
                            value="all",
                            className="mb-3",
                        ),
                        html.Label("Date Range"),
                        dcc.DatePickerRange(
                            id="date-filter",
                            start_date=quality_df["date"].min(),
                            end_date=quality_df["date"].max(),
                            className="mb-3",
                        ),
                    ]),
                ])
            ], md=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Quality Distribution"),
                    dbc.CardBody(dcc.Graph(id="quality-distribution")),
                ], className="mb-3"),
                dbc.Card([
                    dbc.CardHeader("Production Metrics Over Time"),
                    dbc.CardBody(dcc.Graph(id="production-metrics")),
                ]),
            ], md=9),
        ]),

        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Defect Severity Analysis"),
                    dbc.CardBody(dcc.Graph(id="severity-analysis")),
                ])
            ], md=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Automation Level Impact"),
                    dbc.CardBody(dcc.Graph(id="automation-analysis")),
                ])
            ], md=6),
        ], className="mt-4"),
    ], fluid=True)


def create_predictor_tab():
    """Create the Quality Predictor tab content."""
    return dbc.Container([
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Production Parameters"),
                    dbc.CardBody([
                        html.Label("Product Category"),
                        dcc.Dropdown(
                            id="pred-category",
                            options=[{"label": c, "value": c} for c in encoders["category"].classes_],
                            value=encoders["category"].classes_[0],
                            className="mb-3",
                        ),
                        html.Label("Facility"),
                        dcc.Dropdown(
                            id="pred-facility",
                            options=[{"label": f, "value": f} for f in encoders["facility"].classes_],
                            value=encoders["facility"].classes_[0],
                            className="mb-3",
                        ),
                        html.Label("Region"),
                        dcc.Dropdown(
                            id="pred-region",
                            options=[{"label": r, "value": r} for r in encoders["region"].classes_],
                            value=encoders["region"].classes_[0],
                            className="mb-3",
                        ),
                        html.Label("Automation Level"),
                        dcc.Dropdown(
                            id="pred-automation",
                            options=[{"label": a, "value": a} for a in encoders["automation_level"].classes_],
                            value="Fully Automated",
                            className="mb-3",
                        ),
                        html.Label(f"Batch Size: ", id="batch-label"),
                        dcc.Slider(
                            id="pred-batch",
                            min=500, max=5000, step=100, value=2000,
                            marks={500: "500", 2500: "2500", 5000: "5000"},
                            className="mb-3",
                        ),
                        html.Label(f"Cycle Time (min): ", id="cycle-label"),
                        dcc.Slider(
                            id="pred-cycle",
                            min=30, max=180, step=10, value=90,
                            marks={30: "30", 90: "90", 180: "180"},
                            className="mb-3",
                        ),
                        html.Label(f"Temperature (C): ", id="temp-label"),
                        dcc.Slider(
                            id="pred-temp",
                            min=18, max=28, step=0.5, value=22,
                            marks={18: "18", 23: "23", 28: "28"},
                            className="mb-3",
                        ),
                        html.Label(f"Humidity (%): ", id="humidity-label"),
                        dcc.Slider(
                            id="pred-humidity",
                            min=35, max=65, step=1, value=50,
                            marks={35: "35", 50: "50", 65: "65"},
                            className="mb-3",
                        ),
                        html.Label("Operator Shift"),
                        dcc.Dropdown(
                            id="pred-shift",
                            options=[{"label": f"Shift {i}", "value": i} for i in [1, 2, 3]],
                            value=1,
                            className="mb-3",
                        ),
                        dbc.Button("Predict Quality Risk", id="predict-btn", color="danger", className="w-100 mt-3"),
                    ]),
                ])
            ], md=4),
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Prediction Results"),
                    dbc.CardBody(id="prediction-results"),
                ], className="mb-3"),
                dbc.Card([
                    dbc.CardHeader("Feature Importance"),
                    dbc.CardBody(dcc.Graph(id="feature-importance-chart")),
                ]),
            ], md=8),
        ]),
    ], fluid=True)


# Main layout
app.layout = html.Div([
    # Header
    dbc.Navbar(
        dbc.Container([
            dbc.NavbarBrand([
                html.Span("Manufacturing Quality Analytics", className="fw-bold"),
            ], className="ms-2"),
            dbc.Nav([
                dbc.NavItem(dbc.NavLink("Dashboard Demo", href="#", className="text-light")),
            ], className="ms-auto"),
        ], fluid=True),
        color="dark",
        dark=True,
        className="mb-4",
    ),

    # Tabs
    dbc.Container([
        dbc.Tabs([
            dbc.Tab(create_overview_tab(), label="Overview", tab_id="overview"),
            dbc.Tab(create_analysis_tab(), label="Analysis", tab_id="analysis"),
            dbc.Tab(create_predictor_tab(), label="Quality Predictor", tab_id="predictor"),
        ], id="tabs", active_tab="overview"),
    ], fluid=True),

    # Footer
    html.Footer([
        dbc.Container([
            html.Hr(),
            html.P(
                "Manufacturing Quality Analytics Demo - Synthetic Data for Demonstration Purposes",
                className="text-muted text-center",
            ),
        ], fluid=True),
    ], className="mt-4"),
])


# Callbacks
@callback(
    Output("quality-trend-chart", "figure"),
    Input("tabs", "active_tab"),
)
def update_quality_trend(_):
    """Update quality trend chart."""
    monthly = quality_df.groupby(quality_df["date"].dt.to_period("M")).agg({
        "quality_score": "mean",
        "passed_inspection": "mean",
    }).reset_index()
    monthly["date"] = monthly["date"].dt.to_timestamp()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=monthly["date"], y=monthly["quality_score"], name="Quality Score", line=dict(color=COLORS["primary"])),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=monthly["date"], y=monthly["passed_inspection"] * 100, name="Pass Rate %", line=dict(color=COLORS["success"], dash="dash")),
        secondary_y=True,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=300, legend=dict(orientation="h", yanchor="bottom", y=1.02))
    fig.update_yaxes(title_text="Quality Score", secondary_y=False)
    fig.update_yaxes(title_text="Pass Rate %", secondary_y=True)
    return fig


@callback(
    Output("category-quality-chart", "figure"),
    Input("tabs", "active_tab"),
)
def update_category_chart(_):
    """Update category quality chart."""
    cat_quality = quality_df.groupby("category")["quality_score"].mean().sort_values(ascending=True)
    fig = px.bar(x=cat_quality.values, y=cat_quality.index, orientation="h", color_discrete_sequence=[COLORS["primary"]])
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=300, showlegend=False, xaxis_title="Avg Quality Score", yaxis_title="")
    return fig


@callback(
    Output("defect-type-chart", "figure"),
    Input("tabs", "active_tab"),
)
def update_defect_chart(_):
    """Update defect type chart."""
    defects = quality_df[quality_df["has_defect"]]["defect_type"].value_counts()
    fig = px.pie(values=defects.values, names=defects.index, hole=0.4, color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=350)
    return fig


@callback(
    Output("facility-chart", "figure"),
    Input("tabs", "active_tab"),
)
def update_facility_chart(_):
    """Update facility performance chart."""
    facility_stats = quality_df.groupby("facility").agg({
        "quality_score": "mean",
        "has_defect": "mean",
    }).round(2)
    facility_stats["defect_rate"] = facility_stats["has_defect"] * 100
    facility_stats = facility_stats.sort_values("quality_score", ascending=False)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=facility_stats.index, y=facility_stats["quality_score"], name="Quality Score", marker_color=COLORS["primary"]))
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=350, xaxis_title="", yaxis_title="Quality Score")
    return fig


@callback(
    [Output("quality-distribution", "figure"),
     Output("production-metrics", "figure"),
     Output("severity-analysis", "figure"),
     Output("automation-analysis", "figure")],
    [Input("facility-filter", "value"),
     Input("category-filter", "value"),
     Input("date-filter", "start_date"),
     Input("date-filter", "end_date")],
)
def update_analysis_charts(facility, category, start_date, end_date):
    """Update analysis tab charts based on filters."""
    # Filter data
    filtered = quality_df.copy()
    if facility != "all":
        filtered = filtered[filtered["facility"] == facility]
    if category != "all":
        filtered = filtered[filtered["category"] == category]
    if start_date and end_date:
        filtered = filtered[(filtered["date"] >= start_date) & (filtered["date"] <= end_date)]

    # Quality distribution
    fig1 = px.histogram(filtered, x="quality_score", nbins=30, color_discrete_sequence=[COLORS["primary"]])
    fig1.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=250, xaxis_title="Quality Score", yaxis_title="Count")

    # Production metrics over time
    monthly = filtered.groupby(filtered["date"].dt.to_period("M")).agg({
        "batch_size": "sum",
        "scrap_rate": "mean",
    }).reset_index()
    monthly["date"] = monthly["date"].dt.to_timestamp()

    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_trace(go.Bar(x=monthly["date"], y=monthly["batch_size"], name="Production Volume", marker_color=COLORS["primary"]), secondary_y=False)
    fig2.add_trace(go.Scatter(x=monthly["date"], y=monthly["scrap_rate"] * 100, name="Scrap Rate %", line=dict(color=COLORS["warning"])), secondary_y=True)
    fig2.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=250, legend=dict(orientation="h", yanchor="bottom", y=1.02))

    # Severity analysis
    severity_data = filtered[filtered["has_defect"]]["defect_severity"].value_counts()
    colors_severity = {"Minor": COLORS["success"], "Major": COLORS["warning"], "Critical": COLORS["danger"]}
    fig3 = px.bar(x=severity_data.index, y=severity_data.values, color=severity_data.index, color_discrete_map=colors_severity)
    fig3.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=300, showlegend=False, xaxis_title="Severity", yaxis_title="Count")

    # Automation analysis
    auto_stats = filtered.groupby("automation_level").agg({
        "quality_score": "mean",
        "has_defect": "mean",
    }).round(3)
    auto_stats["defect_rate"] = auto_stats["has_defect"] * 100

    fig4 = go.Figure()
    fig4.add_trace(go.Bar(name="Avg Quality", x=auto_stats.index, y=auto_stats["quality_score"], marker_color=COLORS["primary"]))
    fig4.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=300, yaxis_title="Quality Score")

    return fig1, fig2, fig3, fig4


@callback(
    Output("prediction-results", "children"),
    [Input("predict-btn", "n_clicks")],
    [Input("pred-category", "value"),
     Input("pred-facility", "value"),
     Input("pred-region", "value"),
     Input("pred-automation", "value"),
     Input("pred-batch", "value"),
     Input("pred-cycle", "value"),
     Input("pred-temp", "value"),
     Input("pred-humidity", "value"),
     Input("pred-shift", "value")],
)
def predict_quality(n_clicks, category, facility, region, automation, batch, cycle, temp, humidity, shift):
    """Make defect prediction based on input parameters."""
    if not n_clicks:
        return html.Div([
            html.P("Adjust the parameters and click 'Predict Quality Risk' to see the prediction.", className="text-muted"),
        ])

    # Prepare input
    input_data = pd.DataFrame([{
        "category": encoders["category"].transform([category])[0],
        "facility": encoders["facility"].transform([facility])[0],
        "region": encoders["region"].transform([region])[0],
        "automation_level": encoders["automation_level"].transform([automation])[0],
        "batch_size": batch,
        "cycle_time_minutes": cycle,
        "temperature_celsius": temp,
        "humidity_percent": humidity,
        "operator_shift": shift,
    }])

    # Scale and predict
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    defect_prob = probability[1] * 100
    quality_prob = probability[0] * 100

    # Determine risk level
    if defect_prob < 10:
        risk_level = "Low Risk"
        risk_color = COLORS["success"]
        risk_icon = "check-circle"
    elif defect_prob < 25:
        risk_level = "Medium Risk"
        risk_color = COLORS["warning"]
        risk_icon = "exclamation-circle"
    else:
        risk_level = "High Risk"
        risk_color = COLORS["danger"]
        risk_icon = "times-circle"

    return html.Div([
        dbc.Row([
            dbc.Col([
                html.Div([
                    html.I(className=f"fas fa-{risk_icon} fa-3x", style={"color": risk_color}),
                    html.H4(risk_level, className="mt-2", style={"color": risk_color}),
                ], className="text-center"),
            ], md=4),
            dbc.Col([
                html.H5("Prediction Breakdown"),
                dbc.Progress([
                    dbc.Progress(value=quality_prob, color="success", bar=True, label=f"Good: {quality_prob:.1f}%"),
                    dbc.Progress(value=defect_prob, color="danger", bar=True, label=f"Defect: {defect_prob:.1f}%"),
                ], className="mb-3", style={"height": "25px"}),
                html.P(f"Defect Probability: {defect_prob:.1f}%"),
            ], md=8),
        ]),
        html.Hr(),
        html.H6("Recommendations"),
        html.Ul([
            html.Li("Increase automation level") if automation != "Fully Automated" else None,
            html.Li("Reduce batch size for better quality control") if batch > 3000 else None,
            html.Li("Optimize cycle time") if cycle > 120 else None,
            html.Li("Check environmental controls") if temp > 25 or humidity > 60 else None,
            html.Li("Production parameters are within optimal range") if defect_prob < 10 else None,
        ]),
    ])


@callback(
    Output("feature-importance-chart", "figure"),
    Input("tabs", "active_tab"),
)
def update_feature_importance(_):
    """Update feature importance chart."""
    feature_names = ["category", "facility", "region", "automation_level", "batch_size", "cycle_time_minutes", "temperature_celsius", "humidity_percent", "operator_shift"]
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=True)

    fig = px.bar(importance, x="importance", y="feature", orientation="h", color_discrete_sequence=[COLORS["primary"]])
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=350, xaxis_title="Importance", yaxis_title="")
    return fig


if __name__ == "__main__":
    app.run(debug=True, port=8050)
