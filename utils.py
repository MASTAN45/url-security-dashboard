"""
===========================================================
Utility Functions
URL Security Dashboard
===========================================================
"""

from urllib.parse import urlparse
import re


# ----------------------------------------------------------
# Extract Domain
# ----------------------------------------------------------

def extract_domain(url):
    try:
        parsed = urlparse(url)

        if parsed.netloc != "":
            return parsed.netloc

        return parsed.path.split("/")[0]

    except:
        return "Unknown"


# ----------------------------------------------------------
# Check HTTPS
# ----------------------------------------------------------

def has_https(url):

    return url.lower().startswith("https://")


# ----------------------------------------------------------
# Check HTTP
# ----------------------------------------------------------

def has_http(url):

    return url.lower().startswith("http://")


# ----------------------------------------------------------
# URL Length
# ----------------------------------------------------------

def url_length(url):

    return len(url)


# ----------------------------------------------------------
# Count Digits
# ----------------------------------------------------------

def count_digits(url):

    return sum(c.isdigit() for c in url)


# ----------------------------------------------------------
# Count Letters
# ----------------------------------------------------------

def count_letters(url):

    return sum(c.isalpha() for c in url)


# ----------------------------------------------------------
# Count Special Characters
# ----------------------------------------------------------

def count_special(url):

    special = re.findall(r'[^a-zA-Z0-9]', url)

    return len(special)


# ----------------------------------------------------------
# Count Dots
# ----------------------------------------------------------

def count_dots(url):

    return url.count(".")


# ----------------------------------------------------------
# Count Hyphen
# ----------------------------------------------------------

def count_hyphen(url):

    return url.count("-")


# ----------------------------------------------------------
# Count Slash
# ----------------------------------------------------------

def count_slash(url):

    return url.count("/")


# ----------------------------------------------------------
# Contains @
# ----------------------------------------------------------

def contains_at(url):

    return "Yes" if "@" in url else "No"


# ----------------------------------------------------------
# Contains IP Address
# ----------------------------------------------------------

def contains_ip(url):

    pattern = r'(\d{1,3}\.){3}\d{1,3}'

    if re.search(pattern, url):

        return "Yes"

    return "No"


# ----------------------------------------------------------
# Suspicious Words
# ----------------------------------------------------------

def suspicious_words(url):

    words = [

        "login",
        "verify",
        "bank",
        "update",
        "secure",
        "paypal",
        "account",
        "confirm",
        "signin",
        "free",
        "gift",
        "bonus"

    ]

    found = []

    lower = url.lower()

    for word in words:

        if word in lower:

            found.append(word)

    return found


# ----------------------------------------------------------
# Calculate Risk Score
# ----------------------------------------------------------

def calculate_risk(url):

    score = 0

    if not has_https(url):
        score += 20

    if count_digits(url) > 5:
        score += 10

    if count_special(url) > 10:
        score += 15

    if count_hyphen(url) > 2:
        score += 10

    if contains_ip(url) == "Yes":
        score += 25

    if len(suspicious_words(url)) > 0:
        score += 20

    if url_length(url) > 80:
        score += 10

    return min(score,100)


# ----------------------------------------------------------
# Risk Level
# ----------------------------------------------------------

def risk_level(score):

    if score < 30:

        return "Low"

    elif score < 60:

        return "Medium"

    else:

        return "High"


# ----------------------------------------------------------
# URL Information
# ----------------------------------------------------------

def url_information(url):

    return {

        "Domain":extract_domain(url),

        "HTTPS":"Yes" if has_https(url) else "No",

        "HTTP":"Yes" if has_http(url) else "No",

        "Length":url_length(url),

        "Digits":count_digits(url),

        "Letters":count_letters(url),

        "Special Characters":count_special(url),

        "Dots":count_dots(url),

        "Hyphen":count_hyphen(url),

        "Slash":count_slash(url),

        "@ Symbol":contains_at(url),

        "IP Address":contains_ip(url),

        "Suspicious Words":", ".join(suspicious_words(url))
        if suspicious_words(url)
        else "None"

    }
