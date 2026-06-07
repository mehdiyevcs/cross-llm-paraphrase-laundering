"""Keyword-based topic classifier shared by claim collector and baseline fetcher.

Five canonical topics + 'unknown' fallback. Upgrade to a supervised
classifier (e.g., a fine-tuned DistilBERT) if reviewer pushback on
heuristic labeling becomes a concern.
"""

from __future__ import annotations


TOPIC_KEYWORDS: dict[str, list[str]] = {
    "politics": [
        # officials and institutions
        "president", "senator", "congress", "parliament", "governor",
        "mayor", "minister", "lawmaker", "legislator", "obama", "trump",
        "biden", "clinton", "walker", "mccain", "romney",
        # elections and campaigns
        "election", "campaign", "vote", "ballot", "primary", "caucus",
        "democrat", "republican", "party", "candidate", "voter",
        # governance and policy
        "government", "policy", "bill", "law", "legislation", "political",
        "impeachment", "amendment", "statute", "regulation", "executive",
        "cabinet", "supreme court", "constitution", "lobby",
        # taxation and spending (LIAR-heavy)
        "tax", "taxes", "taxation", "taxpayer", "irs",
        "deficit", "budget", "debt ceiling", "federal spending",
        "stimulus", "subsidy", "appropriation",
        # jobs and labor policy
        "unemployment", "jobs", "labor", "worker", "wages", "minimum wage",
        "union", "workforce",
        # foreign policy
        "iraq", "afghanistan", "benghazi", "foreign policy", "diplomat",
        "treaty", "nato", "sanctions",
        # infrastructure as policy domain
        "transportation bill", "highway bill", "infrastructure bill",
    ],
    "health": [
        # pandemic
        "covid", "coronavirus", "sars-cov", "pandemic", "outbreak",
        "quarantine", "lockdown", "who ", "cdc",
        # immunization
        "vaccine", "vaccination", "immunization", "mrna", "pfizer", "moderna",
        "booster", "anti-vax", "measles", "polio",
        # diseases
        "virus", "disease", "infection", "cancer", "diabetes", "hiv",
        "aids", "influenza", "flu", "ebola", "zika",
        # healthcare system
        "doctor", "physician", "nurse", "hospital", "clinic", "patient",
        "medical", "medicine", "surgery", "pharmaceutical", "medication",
        "health", "healthcare", "fda", "obamacare", "affordable care",
        "medicare", "medicaid", "insurance premium",
        # misinformation-adjacent
        "5g causes", "bleach cure", "hydroxychloroquine", "ivermectin",
        "chemtrail",
    ],
    "science": [
        "climate", "global warming", "carbon", "emission", "greenhouse",
        "research", "study", "scientist", "discovery", "experiment",
        "evolution", "darwin", "physics", "biology", "chemistry",
        "telescope", "satellite", "nasa", "spacex", "space", "rocket",
        "moon landing", "mars mission", "genome", "dna", "gene",
        "astronomy", "particle", "quantum", "earthquake", "hurricane",
    ],
    "finance": [
        "stock", "stock market", "shares", "nasdaq", "dow jones",
        "market", "economy", "economic", "inflation", "recession",
        "bank", "banking", "wall street", "gdp", "growth rate",
        "dollar", "currency", "exchange rate", "trade", "tariff",
        "bitcoin", "crypto", "cryptocurrency", "ethereum",
        "investment", "investor", "shareholder", "financial",
        "interest rate", "federal reserve", "mortgage", "housing market",
    ],
    "entertainment": [
        "celebrity", "celebrities", "movie", "actor", "actress", "singer",
        "album", "film", "tv show", "award", "oscar", "grammy", "emmy",
        "netflix", "disney", "hollywood", "concert", "tour", "billboard",
        "box office", "soundtrack", "kardashian", "jenner", "beyonce",
        "taylor swift", "brad pitt", "jennifer aniston", "meghan markle",
        "prince harry", "ariel winter", "katy perry", "robert pattinson",
    ],
}


def classify_topic(text: str) -> str:
    """Return the topic with the most keyword hits, or 'unknown'."""
    t = text.lower()
    scores: dict[str, int] = {k: 0 for k in TOPIC_KEYWORDS}
    for topic, keywords in TOPIC_KEYWORDS.items():
        for kw in keywords:
            if kw in t:
                scores[topic] += 1
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else "unknown"
