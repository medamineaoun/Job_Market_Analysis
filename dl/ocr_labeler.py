"""
OCR-based CV labeling — Chapitre 04 Deep Learning (Objectif 1 + 2)

Extrait le texte d'une image de CV via Tesseract, puis détecte :
  - domain      : catégorie métier (15 classes)
  - domain_group: Dev ou Data
  - seniority   : Junior ou Senior
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageEnhance, ImageFilter
    import pytesseract

    TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

# ──────────────────────────────────────────────
# 1.  Prétraitement image (améliore le résultat OCR)
# ──────────────────────────────────────────────

def preprocess_for_ocr(image_path: str | Path) -> np.ndarray:
    """
    Pipeline de prétraitement :
      1. Grayscale
      2. Redimensionnement si trop petit
      3. Amélioration contraste (CLAHE)
      4. Binarisation adaptative (Otsu)
    """
    img = cv2.imread(str(image_path))
    if img is None:
        img = np.array(Image.open(str(image_path)).convert("RGB"))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    if max(h, w) < 1000:
        scale = 1000 / max(h, w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return binary


def extract_text_ocr(image_path: str | Path, lang: str = "eng") -> str:
    """Prétraite l'image et applique Tesseract OCR."""
    if not OCR_AVAILABLE:
        raise ImportError("pytesseract / cv2 non installé")
    try:
        preprocessed = preprocess_for_ocr(image_path)
        pil_img = Image.fromarray(preprocessed)
        config = "--oem 3 --psm 6"
        text = pytesseract.image_to_string(pil_img, lang=lang, config=config)
        return text
    except Exception:
        try:
            pil_img = Image.open(str(image_path)).convert("L")
            text = pytesseract.image_to_string(pil_img)
            return text
        except Exception:
            return ""


# ──────────────────────────────────────────────
# 2.  Dictionnaire de mots-clés par domaine
# ──────────────────────────────────────────────

DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "Data Science": [
        "data science", "machine learning", "deep learning", "neural network",
        "tensorflow", "keras", "pytorch", "scikit", "sklearn", "data scientist",
        "predictive model", "regression", "classification", "nlp", "natural language",
        "computer vision", "data analysis", "statistics", "r programming", "pandas",
        "numpy", "matplotlib", "seaborn", "jupyter", "data mining",
    ],
    "Database": [
        "database administrator", "dba", "oracle dba", "sql server", "mysql",
        "postgresql", "mongodb", "nosql", "database design", "etl", "data warehouse",
        "oracle", "db2", "pl/sql", "t-sql", "database management",
    ],
    "Business Analyst": [
        "business analyst", "business analysis", "requirements gathering",
        "stakeholder", "use case", "brd", "frd", "process improvement",
        "gap analysis", "business process", "agile business", "scrum analyst",
        "jira", "confluence", "business intelligence", "tableau", "power bi",
    ],
    "Python Developer": [
        "python developer", "django", "flask", "fastapi", "celery", "python scripting",
        "python programming", "python engineer", "rest api python", "web scraping",
        "automation python", "pandas", "sqlalchemy",
    ],
    "Java Developer": [
        "java developer", "spring boot", "spring framework", "hibernate", "maven",
        "gradle", "j2ee", "java ee", "microservices java", "java programming",
        "java engineer", "jvm", "junit", "struts",
    ],
    ".NET Developer": [
        ".net developer", "c# developer", "asp.net", "dotnet", ".net core",
        "entity framework", "wpf", "winforms", "c# programming", "blazor",
        "xamarin", "azure functions", "visual studio",
    ],
    "DevOps": [
        "devops engineer", "docker", "kubernetes", "ci/cd", "jenkins", "gitlab ci",
        "terraform", "ansible", "chef", "puppet", "infrastructure as code",
        "aws devops", "azure devops", "sre", "site reliability", "linux admin",
        "bash scripting", "containerization",
    ],
    "React Developer": [
        "react developer", "reactjs", "react.js", "frontend developer",
        "javascript developer", "typescript", "next.js", "redux", "graphql",
        "html css", "web developer", "vue.js", "angular", "webpack", "nodejs",
    ],
    "SAP Developer": [
        "sap developer", "abap", "sap hana", "sap basis", "sap mm",
        "sap sd", "sap fi", "sap consultant", "sap implementation", "sap erp",
        "sap s/4hana", "sap bw", "sap bo", "sap crm",
    ],
    "SQL Developer": [
        "sql developer", "t-sql", "pl/sql", "stored procedure", "sql query",
        "database developer", "sql programming", "bi developer", "ssrs",
        "ssis", "ssas", "sql server developer",
    ],
    "Testing": [
        "qa engineer", "software tester", "test engineer", "selenium",
        "test automation", "manual testing", "automated testing", "jira testing",
        "quality assurance", "test plan", "test case", "regression testing",
        "performance testing", "cucumber", "testng", "junit testing",
    ],
    "IT": [
        "it support", "system administrator", "network administrator",
        "help desk", "technical support", "it manager", "it specialist",
        "desktop support", "active directory", "windows server", "vmware",
        "it infrastructure",
    ],
    "Network Security": [
        "network security", "cybersecurity", "information security", "firewall",
        "penetration testing", "ethical hacking", "siem", "vulnerability assessment",
        "iso 27001", "cissp", "ceh", "security analyst", "network engineer",
        "cisco", "wireshark", "intrusion detection",
    ],
    "Blockchain": [
        "blockchain", "ethereum", "solidity", "smart contract", "defi",
        "cryptocurrency", "web3", "nft", "hyperledger", "chaincode",
        "distributed ledger", "metamask",
    ],
    "Web Design": [
        "web designer", "ui designer", "ux designer", "photoshop", "illustrator",
        "figma", "adobe xd", "sketch", "graphic designer", "ui/ux", "wireframe",
        "prototype", "responsive design", "css design", "web design",
    ],
}

DATA_DOMAINS = {"Data Science", "Database", "Business Analyst"}

SENIOR_KEYWORDS = [
    "senior", "sr.", " sr ", "lead", "principal", "architect",
    "director", "head of", "manager", "expert", "10+ years", "8+ years",
    "10 years", "9 years", "8 years", "7 years", "6 years", "5+ years",
    "5 years of experience", "experienced professional",
]
JUNIOR_KEYWORDS = [
    "junior", "jr.", " jr ", "intern", "internship", "entry level",
    "entry-level", "graduate", "fresher", "student", "trainee",
    "0-1 year", "0-2 year", "1 year of", "2 years of", "recent graduate",
    "new graduate", "associate developer",
]


# ──────────────────────────────────────────────
# 3.  Détecteurs de labels depuis le texte OCR
# ──────────────────────────────────────────────

def detect_domain(text: str) -> str | None:
    """Retourne le domaine avec le plus de mots-clés trouvés, ou None."""
    if not text:
        return None
    lower = text.lower()
    scores: dict[str, int] = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in lower)
        if hits > 0:
            scores[domain] = hits
    if not scores:
        return None
    return max(scores, key=lambda d: scores[d])


def detect_domain_group(domain: str | None) -> str | None:
    if domain is None:
        return None
    return "Data" if domain in DATA_DOMAINS else "Dev"


def detect_seniority(text: str) -> str | None:
    if not text:
        return None
    lower = text.lower()
    senior_hits = sum(1 for kw in SENIOR_KEYWORDS if kw in lower)
    junior_hits = sum(1 for kw in JUNIOR_KEYWORDS if kw in lower)
    if senior_hits > junior_hits and senior_hits > 0:
        return "Senior"
    if junior_hits > senior_hits and junior_hits > 0:
        return "Junior"
    return None


def label_image(image_path: str | Path) -> dict:
    """
    Retourne { text, domain, domain_group, seniority }
    à partir du texte OCR extrait de l'image.
    """
    text = extract_text_ocr(image_path)
    domain = detect_domain(text)
    return {
        "text": text,
        "domain": domain,
        "domain_group": detect_domain_group(domain),
        "seniority": detect_seniority(text),
    } 
