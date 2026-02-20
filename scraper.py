import os
import json
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup
from uuid import uuid4
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager

TARGET_URL = "https://www.esafety.gov.au/parents/issues-and-advice/parental-controls"
DEFAULT_TIMEOUT = 30


def create_session(retries: int = 3, backoff_factor: float = 1.0) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"})
    return session


def fetch_page(session: requests.Session, url: str, timeout: int = DEFAULT_TIMEOUT) -> str:
    resp = session.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def fetch_page_with_selenium(url: str, timeout: int = DEFAULT_TIMEOUT) -> str:
    options = Options()
    options.headless = True
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1920,1080")
    # Install driver if necessary
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=options)
    try:
        driver.get(url)
        WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "main,article,body"))
        )
        return driver.page_source
    finally:
        try:
            driver.quit()
        except Exception:
            pass


def extract_text(html: str) -> list:
    soup = BeautifulSoup(html, "html.parser")
    # Prefer main/article sections, fallback to body
    container = soup.find("main") or soup.find("article") or soup.find("body")
    paragraphs = []
    if not container:
        return paragraphs
    # Collect headings and paragraphs in order
    for elem in container.find_all(["h1", "h2", "h3", "p", "li"]):
        text = elem.get_text(separator=" ", strip=True)
        if text:
            paragraphs.append(text)
    return paragraphs


def chunk_paragraphs(paragraphs: list, chunk_size_chars: int = 1000, overlap_chars: int = 200) -> list:
    chunks = []
    buffer = ""
    for p in paragraphs:
        if len(buffer) + len(p) + 1 <= chunk_size_chars:
            buffer = buffer + "\n\n" + p if buffer else p
        else:
            if buffer:
                chunks.append(buffer)
            # if single paragraph too big, split it
            if len(p) > chunk_size_chars:
                start = 0
                while start < len(p):
                    end = start + chunk_size_chars
                    chunks.append(p[start:end])
                    start = end - overlap_chars
            else:
                buffer = p
    if buffer:
        chunks.append(buffer)
    return chunks


def save_chunks(chunks: list, url: str, out_path: str = "data/chunks.jsonl"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, c in enumerate(chunks):
            doc = {"id": str(uuid4()), "text": c, "meta": {"source": url, "chunk_index": i}}
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} chunks to {out_path}")


def main():
    session = create_session(retries=4, backoff_factor=1.0)
    try:
        html = fetch_page(session, TARGET_URL, timeout=DEFAULT_TIMEOUT)
    except requests.exceptions.RequestException as exc:
        print(f"Primary fetch failed: {exc}. Falling back to Selenium...")
        try:
            html = fetch_page_with_selenium(TARGET_URL, timeout=DEFAULT_TIMEOUT)
        except Exception as sexc:
            print(f"Selenium fallback failed: {sexc}")
            return
    paragraphs = extract_text(html)
    if not paragraphs:
        print("No paragraphs extracted; page structure might have changed.")
        return
    chunks = chunk_paragraphs(paragraphs, chunk_size_chars=1200, overlap_chars=200)
    save_chunks(chunks, TARGET_URL)


if __name__ == "__main__":
    main()


