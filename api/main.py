import os
import sys
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# ==========================================================
# PROJECT ROOT
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.append(str(BASE_DIR))

# ==========================================================
# IMPORT PREDICTION FUNCTION
# ==========================================================

from ml.predict import predict_customer

# ==========================================================
# FASTAPI APP
# ==========================================================

app = FastAPI(
    title="Shoppers Intent Prediction API",
    version="1.0.0"
)

# ==========================================================
# STATIC & TEMPLATE
# ==========================================================

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "api" / "static"),
    name="static"
)

templates = Jinja2Templates(
    directory=BASE_DIR / "api" / "templates"
)

# ==========================================================
# HOME PAGE
# ==========================================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
    request,
    "index.html",
    {
        "title": "Shoppers Intent Prediction"
    }
)

# ==========================================================
# PREDICTION API
# ==========================================================

@app.post("/predict")
async def predict(

    Administrative: int = Form(...),
    Administrative_Duration: float = Form(...),

    Informational: int = Form(...),
    Informational_Duration: float = Form(...),

    ProductRelated: int = Form(...),
    ProductRelated_Duration: float = Form(...),

    BounceRates: float = Form(...),
    ExitRates: float = Form(...),
    PageValues: float = Form(...),
    SpecialDay: float = Form(...),

    OperatingSystems: int = Form(...),
    Browser: int = Form(...),
    Region: int = Form(...),
    TrafficType: int = Form(...),

    Weekend: bool = Form(...),

    Month: str = Form(...),
    VisitorType: str = Form(...),
):

    customer = {

        "Administrative": Administrative,
        "Administrative_Duration": Administrative_Duration,

        "Informational": Informational,
        "Informational_Duration": Informational_Duration,

        "ProductRelated": ProductRelated,
        "ProductRelated_Duration": ProductRelated_Duration,

        "BounceRates": BounceRates,
        "ExitRates": ExitRates,

        "PageValues": PageValues,
        "SpecialDay": SpecialDay,

        "OperatingSystems": OperatingSystems,
        "Browser": Browser,
        "Region": Region,
        "TrafficType": TrafficType,

        "Weekend": Weekend,

        "Month": Month,
        "VisitorType": VisitorType,
    }

    result = predict_customer(customer)

    return JSONResponse(result)

# ==========================================================
# HEALTH CHECK
# ==========================================================

@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "model": "loaded"
    }

# ==========================================================
# LOCAL RUN
# ==========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )