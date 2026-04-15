# Manufacturing Quality Analytics Dashboard

Interactive dashboard for monitoring production quality, defect tracking, and predictive quality analytics for manufacturing operations.

Built with Python Dash, this application demonstrates real-time quality monitoring, data visualization, and machine learning-powered defect prediction.

## Features

- **Quality Monitoring**: Track quality scores, pass rates, and defect rates across facilities
- **Interactive Analysis**: Filter and explore data by facility, category, and date range
- **Defect Prediction**: ML-powered risk assessment based on production parameters
- **Visual Analytics**: Charts and graphs for quality trends, distributions, and comparisons

## Quick Start

### Prerequisites

- Python 3.9+
- pip or uv package manager

### Installation

```bash
# Clone the repository
git clone https://github.com/your-org/manufacturing-quality-analytics.git
cd manufacturing-quality-analytics

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Generate Data and Train Model

```bash
# Generate synthetic manufacturing data
python data/generate_data.py

# Train the defect prediction model
python ml/train_model.py
```

### Run the Application

```bash
python app.py
```

Open your browser to [http://localhost:8050](http://localhost:8050)

## Project Structure

```
3M_ManufacturingQuality/
├── app.py                    # Main Dash application
├── requirements.txt          # Python dependencies
├── data/
│   ├── generate_data.py      # Synthetic data generation
│   ├── products.csv          # Product master data
│   ├── production_lines.csv  # Production line data
│   ├── quality_records.csv   # Quality inspection records
│   └── daily_production.csv  # Daily production summary
└── ml/
    ├── train_model.py        # Model training script
    ├── defect_model.joblib   # Trained Random Forest model
    ├── scaler.joblib         # Feature scaler
    ├── encoders.joblib       # Label encoders
    └── model_metadata.json   # Model performance metrics
```

## Dashboard Tabs

### Overview
- Key Performance Indicators (KPIs)
- Quality score trends over time
- Quality by product category
- Defect distribution by type
- Facility performance comparison

### Analysis
- Interactive filtering (facility, category, date range)
- Quality score distribution
- Production metrics over time
- Defect severity analysis
- Automation level impact

### Quality Predictor
- Input production parameters
- Get real-time defect risk prediction
- View feature importance
- Receive actionable recommendations

## Data Description

### Synthetic Datasets

**Products**: 50 products across 6 categories
- Industrial Adhesives, Abrasives, Industrial Tapes
- Safety Equipment, Filtration Products, Electronic Materials

**Production Lines**: 15 lines across 6 global facilities
- St. Paul (MN), Austin (TX), Neuss (Germany)
- Shanghai (China), Bangalore (India), Sao Paulo (Brazil)

**Quality Records**: 10,000 inspection records
- Quality scores, pass/fail status
- Defect types and severity
- Environmental conditions (temperature, humidity)
- Production metrics (batch size, cycle time)

## Machine Learning Model

**Algorithm**: Random Forest Classifier

**Target**: Defect occurrence prediction

**Features**:
- Product category
- Facility and region
- Automation level
- Batch size
- Cycle time
- Temperature and humidity
- Operator shift

**Performance** (typical):
- Accuracy: ~85%
- ROC-AUC: ~0.80

## Deployment

### Local Development

```bash
python app.py
```

### Production Deployment with Gunicorn

```bash
gunicorn app:server -b 0.0.0.0:8050 -w 4
```

### Docker

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python data/generate_data.py && python ml/train_model.py

EXPOSE 8050
CMD ["gunicorn", "app:server", "-b", "0.0.0.0:8050"]
```

```bash
docker build -t manufacturing-quality .
docker run -p 8050:8050 manufacturing-quality
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `PORT` | Application port | 8050 |
| `DEBUG` | Enable debug mode | False |

### Customization

Edit `app.py` to customize:
- Color scheme (COLORS dict)
- KPI thresholds
- Chart configurations
- Prediction thresholds

## API Reference

The Dash application exposes a Flask server at `app.server` which can be used for:
- Custom API endpoints
- Health checks
- Integration with other services

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Make your changes
4. Run tests
5. Submit a pull request

## License

MIT License - See LICENSE file for details.

## Acknowledgments

- Built with [Dash](https://dash.plotly.com/) by Plotly
- Styled with [Dash Bootstrap Components](https://dash-bootstrap-components.opensource.faculty.ai/)
- ML powered by [scikit-learn](https://scikit-learn.org/)

---

**Note**: This application uses synthetic data for demonstration purposes only. The data does not represent any real manufacturing operations or quality metrics.
