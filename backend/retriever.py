"""
retriever.py — 4-layer hybrid retrieval across all 5 Qdrant collections.

Adapted from the evaluation-phase retrieval.py (source of truth).

Layer 1 — Qdrant metadata pre-filter (per collection)
Layer 2 — Dense vector search (AtmicEmbeddingv1, query_points API)
Layer 3 — Keyword-boosted BM25 (in-memory, domain keyword repetition)
Layer 4 — 3-way RRF fusion (dense + BM25 + metadata tag match)
"""
from __future__ import annotations

import logging
import re
import string
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

import embedder
from config import cfg

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Domain keyword dictionary
# Maps surface form → canonical concept used in payload tags
# ─────────────────────────────────────────────────────────────────────────────
DOMAIN_KEYWORDS: Dict[str, str] = {
    # ── self_identity ─────────────────────────────────────────────────────
    "abidance in the self":           "self_identity",
    "absolute":                       "self_identity",
    "absolute being":                 "self_identity",
    "absolute consciousness":         "self_identity",
    "ajata":                          "self_identity",
    "akasa":                          "self_identity",
    "atma":                           "self_identity",
    "atma vichara":                   "self_identity",
    "atma-vidya":                     "self_identity",
    "atman":                          "self_identity",
    "being":                          "self_identity",
    "brahman":                        "self_identity",
    "brahmana-svami":                 "self_identity",
    "cit":                            "self_identity",
    "dehatma buddhi":                 "self_identity",
    "ekatma vivekam":                 "self_identity",
    "eternal self":                   "self_identity",
    "existence, knowledge and bliss": "self_identity",
    "god":                            "self_identity",
    "heart":                          "self_identity",
    "heart centre":                   "self_identity",
    "hridayam":                       "self_identity",
    "i am that":                      "self_identity",
    "i thought":                      "self_identity",
    "i-i":                            "self_identity",
    "i-thought":                      "self_identity",
    "in-dweller":                     "self_identity",
    "individual self":                "self_identity",
    "ishvara":                        "self_identity",
    "ishwara":                        "self_identity",
    "isvara":                         "self_identity",
    "iswara":                         "self_identity",
    "jivatman":                       "self_identity",
    "mahatma":                        "self_identity",
    "mahatmas":                       "self_identity",
    "non-self":                       "self_identity",
    "paramatma":                      "self_identity",
    "paramatman":                     "self_identity",
    "peace":                          "self_identity",
    "perfect self":                   "self_identity",
    "pseudo-i":                       "self_identity",
    "pure consciousness":             "self_identity",
    "pure self":                      "self_identity",
    "purusha":                        "self_identity",
    "quest of the self":              "self_identity",
    "real consciousness":             "self_identity",
    "real nature":                    "self_identity",
    "real self":                      "self_identity",
    "reality":                        "self_identity",
    "sat":                            "self_identity",
    "sat-sangam":                     "self_identity",
    "satsanga":                       "self_identity",
    "satsangh":                       "self_identity",
    "sattvic":                        "self_identity",
    "self":                           "self_identity",
    "self knowledge":                 "self_identity",
    "self-awareness":                 "self_identity",
    "self-consciousness":             "self_identity",
    "self-enquiry":                   "self_identity",
    "self-inquiry":                   "self_identity",
    "self-luminous":                  "self_identity",
    "self-realization":               "self_identity",
    "self-realized":                  "self_identity",
    "self-reliance":                  "self_identity",
    "self-sacrifice":                 "self_identity",
    "self-surrender":                 "self_identity",
    "soul":                           "self_identity",
    "source":                         "self_identity",
    "spirit":                         "self_identity",
    "sphurana":                       "self_identity",
    "spiritual aspirant":             "self_identity",
    "spiritual guide":                "self_identity",
    "supreme being":                  "self_identity",
    "tat tvam asi":                   "self_identity",
    "true nature":                    "self_identity",
    "truth":                          "self_identity",
    "viswatma darshan":               "self_identity",

    # ── ego / mind / vasanas ──────────────────────────────────────────────
    "agamya":                         "ego",
    "ahankara":                       "ego",
    "avidya":                         "ego",
    "body-consciousness":             "ego",
    "bondage":                        "ego",
    "chitjadagranthi":                "ego",
    "duality":                        "ego",
    "ego":                            "ego",
    "ignorance":                      "ego",
    "jiva":                           "ego",
    "jivas":                          "ego",
    "manas":                          "ego",
    "maya":                           "ego",
    "mind":                           "ego",
    "nescience":                      "ego",
    "prarabdha":                      "ego",
    "prarabdha karma":                "ego",
    "samskaras":                      "ego",
    "sanchita":                       "ego",
    "vasana":                         "ego",
    "vasanas":                        "ego",

    # ── vichara / enquiry ─────────────────────────────────────────────────
    "avichara":                       "vichara",
    "enquire":                        "vichara",
    "enquiry":                        "vichara",
    "enquiry method":                 "vichara",
    "jnana enquiry":                  "vichara",
    "quest method":                   "vichara",
    "vichara":                        "vichara",
    "vichara marga":                  "vichara",
    "who am i":                       "vichara",

    # ── liberation / realisation ──────────────────────────────────────────
    "ajnani":                         "liberation",
    "enlightenment":                  "liberation",
    "freedom":                        "liberation",
    "illumination":                   "liberation",
    "jnani":                          "liberation",
    "jnanis":                         "liberation",
    "liberation":                     "liberation",
    "mahanirvana":                    "liberation",
    "moksha":                         "liberation",
    "mukta":                          "liberation",
    "mukti":                          "liberation",
    "realization":                    "liberation",
    "realized soul":                  "liberation",
    "release":                        "liberation",
    "salvation":                      "liberation",

    # ── jnana ─────────────────────────────────────────────────────────────
    "brahma jnana":                   "jnana",
    "brahma vidya":                   "jnana",
    "brahma-jnana":                   "jnana",
    "jnana":                          "jnana",
    "jnana marga":                    "jnana",
    "jnana mata":                     "jnana",
    "jnana yoga":                     "jnana",

    # ── bhakti / devotion ─────────────────────────────────────────────────
    "arathi":                         "bhakti",
    "arati":                          "bhakti",
    "bhakta":                         "bhakti",
    "bhaktas":                        "bhakti",
    "bhakti":                         "bhakti",
    "bhakti marga":                   "bhakti",
    "bhakti yoga":                    "bhakti",
    "devotee":                        "bhakti",
    "devotees":                       "bhakti",
    "ishta devata":                   "bhakti",
    "parabhakti":                     "bhakti",
    "puja":                           "bhakti",
    "surrender":                      "bhakti",

    # ── karma yoga ────────────────────────────────────────────────────────
    "ahimsa paramo dharma":           "karma_yoga",
    "dharma":                         "karma_yoga",
    "grihastha":                      "karma_yoga",
    "karma":                          "karma_yoga",
    "karma yoga":                     "karma_yoga",
    "karmas":                         "karma_yoga",
    "karma marga":                    "karma_yoga",
    "seva":                           "karma_yoga",

    # ── pranayama / breath ────────────────────────────────────────────────
    "breath control":                 "pranayama",
    "hatapranayama":                  "pranayama",
    "hatha pranayama":                "pranayama",
    "kumbhaka":                       "pranayama",
    "kumbhakam":                      "pranayama",
    "kundalini":                      "pranayama",
    "nadis":                          "pranayama",
    "prana":                          "pranayama",
    "pranayama":                      "pranayama",
    "sushumna":                       "pranayama",

    # ── sadhana / practice ────────────────────────────────────────────────
    "abhyasa":                        "sadhana_type",
    "asana":                          "sadhana_type",
    "ashtanga yoga":                  "sadhana_type",
    "aspirants":                      "sadhana_type",
    "chela":                          "sadhana_type",
    "chelas":                         "sadhana_type",
    "concentration":                  "sadhana_type",
    "contemplation":                  "sadhana_type",
    "dhyana":                         "sadhana_type",
    "diksha":                         "sadhana_type",
    "gayatri japa":                   "sadhana_type",
    "hatha yoga":                     "sadhana_type",
    "japa":                           "sadhana_type",
    "japas":                          "sadhana_type",
    "manana":                         "sadhana_type",
    "mantra":                         "sadhana_type",
    "mantram":                        "sadhana_type",
    "mantras":                        "sadhana_type",
    "meditation":                     "sadhana_type",
    "mumukshu":                       "sadhana_type",
    "nididhyasana":                   "sadhana_type",
    "niyama":                         "sadhana_type",
    "parivrajaka":                    "sadhana_type",
    "practice":                       "sadhana_type",
    "raja yoga":                      "sadhana_type",
    "sadhaka":                        "sadhana_type",
    "sadhakas":                       "sadhana_type",
    "sadhana":                        "sadhana_type",
    "sadhanas":                       "sadhana_type",
    "sadhu":                          "sadhana_type",
    "sakti":                          "sadhana_type",
    "seeker":                         "sadhana_type",
    "shakti":                         "sadhana_type",
    "sravana":                        "sadhana_type",
    "tapas":                          "sadhana_type",
    "upadesa":                        "sadhana_type",
    "upadesa tanippakal":             "sadhana_type",
    "yama":                           "sadhana_type",
    "yoga":                           "sadhana_type",

    # ── guru / silence / grace ────────────────────────────────────────────
    "anugraha":                       "guru_silence",
    "bhagavan":                       "guru_silence",
    "dakshinamurti":                  "guru_silence",
    "daksinamurti":                   "guru_silence",
    "darsana":                        "guru_silence",
    "disciple":                       "guru_silence",
    "disciples":                      "guru_silence",
    "discipleship":                   "guru_silence",
    "divine grace":                   "guru_silence",
    "grace":                          "guru_silence",
    "guru":                           "guru_silence",
    "maharshi":                       "guru_silence",
    "master":                         "guru_silence",
    "masters":                        "guru_silence",
    "mauna":                          "guru_silence",
    "mouna":                          "guru_silence",
    "preceptor":                      "guru_silence",
    "presence":                       "guru_silence",
    "ramana maharshi":                "guru_silence",
    "sad-guru":                       "guru_silence",
    "sadguru":                        "guru_silence",
    "silence":                        "guru_silence",
    "siva":                           "guru_silence",
    "sraddha":                        "guru_silence",
    "sri bhagavan":                   "guru_silence",
    "vibhuti":                        "guru_silence",

    # ── state / experience ────────────────────────────────────────────────
    "absorption":                     "state_experience",
    "ananda":                         "state_experience",
    "beatitude":                      "state_experience",
    "bliss":                          "state_experience",
    "brahma nirvana":                 "state_experience",
    "deep sleep":                     "state_experience",
    "dream":                          "state_experience",
    "dreamless sleep":                "state_experience",
    "equanimity":                     "state_experience",
    "jagrat":                         "state_experience",
    "kevala nirvikalpa samadhi":      "state_experience",
    "mahanirvana":                    "state_experience",
    "mahasamadhi":                    "state_experience",
    "manolaya":                       "state_experience",
    "manonasa":                       "state_experience",
    "nidra":                          "state_experience",
    "nirvikalpa":                     "state_experience",
    "sahaja":                         "state_experience",
    "sahaja nirvikalpa samadhi":      "state_experience",
    "sahaja samadhi":                 "state_experience",
    "samadhi":                        "state_experience",
    "savikalpa":                      "state_experience",
    "stillness":                      "state_experience",
    "sushupti":                       "state_experience",
    "turiya":                         "state_experience",
    "waking":                         "state_experience",
    "yoga nidra":                     "state_experience",

    # ── consciousness ─────────────────────────────────────────────────────
    "consciousness":                  "consciousness",
    "drishti":                        "consciousness",
    "pratyaksha":                     "consciousness",
    "seer":                           "consciousness",
    "witness":                        "consciousness",

    # ── post liberation ───────────────────────────────────────────────────
    "avadhuta":                       "post_liberation",
    "avadhutha":                      "post_liberation",
    "sage":                           "post_liberation",
    "siddha":                         "post_liberation",
    "siddhis":                        "post_liberation",

    # ── vairagya / renunciation ───────────────────────────────────────────
    "dispassion":                     "vairagya",
    "renunciation":                   "vairagya",
    "sannyasa":                       "vairagya",
    "sannyasi":                       "vairagya",
    "sannyasin":                      "vairagya",
    "vairagya":                       "vairagya",
    "vairagya purusha":               "vairagya",
    "vivekacudamani":                 "vairagya",

    # ── grace / Arunachala attraction ─────────────────────────────────────
    "arunacalesvara":                 "grace_attraction",
    "arunachala":                     "grace_attraction",
    "circumambulation":               "grace_attraction",
    "deepam":                         "grace_attraction",
    "giri":                           "grace_attraction",
    "girivalam":                      "grace_attraction",
    "karthigai":                      "grace_attraction",
    "longing":                        "devotion_longing",
    "pradakshina":                    "grace_attraction",
    "viraha":                         "devotion_longing",

    # ── diet / body ───────────────────────────────────────────────────────
    "brahmacharya":                   "diet_body",
    "celibacy":                       "diet_body",
    "diet":                           "diet_body",

    # ── life phases (ramana_life collection) ──────────────────────────────
    # Surface terms → canonical life-phase concept key.
    # Stored as `themes` values by tagger.py; matched by _metadata_rank at
    # query time using the same concept vocabulary as infer_life_phase().
    "venkataraman":                   "advent_family",
    "sundaram iyer":                  "advent_family",
    "alagammal":                      "advent_family",
    "tiruchuzhi":                     "advent_family",
    "pramadi":                        "advent_family",
    "dindigul":                       "childhood",
    "childhood":                      "childhood",
    "boyhood":                        "early_life",
    "tiruchuli":                      "early_life",
    "periapuranam":                   "pre_awakening",
    "sekkizhar":                      "pre_awakening",
    "death experience":               "awakening",
    "death-experience":               "awakening",
    "1896":                           "awakening",
    "maulvi":                         "awakening",
    "tiruvannamalai station":         "awakening",
    "great journey":                  "awakening",
    "tonsure":                        "initiation",
    "sacred thread":                  "initiation",
    "pathala lingam":                 "tapas_austerities",
    "gurumurtam":                     "tapas_austerities",
    "austerity":                      "tapas_austerities",
    "austerities":                    "tapas_austerities",
    "virupaksha cave":                "hill_years",
    "skandasramam":                   "hill_years",
    "seshadri swami":                 "hill_years",
    "vichara sangraha":               "teaching_years",
    "seshayya":                       "teaching_years",
    "daily routine":                  "ashram",
    "kitchen":                        "ashram",
    "cow lakshmi":                    "animals_nature",
    "squirrels":                      "animals_nature",
    "echammal":                       "disciples_devotees",
    "mudaliar":                       "disciples_devotees",
    "tumour":                         "mahasamadhi",
    "1950":                           "mahasamadhi",

    # ── glossary-derived terms (98 new entries from ramana_glossary.csv) ─────
    # Purely additive — existing queries and scores are unaffected.
    # Only fires when these specific terms appear in a user query.
    "abhyasa":                        "sadhana_type",
    "advaita vedanta":                "jnana",
    "agamya":                         "ego",
    "ahimsa paramo dharma":           "karma_yoga",
    "arathi":                         "bhakti",
    "arati":                          "bhakti",
    "ashtanga yoga":                  "sadhana_type",
    "ashtavakra gita":                "composition",
    "atma":                           "self_identity",
    "avadhuta":                       "post_liberation",
    "avadhutha":                      "post_liberation",
    "avichara":                       "vichara",
    "bhakti marga":                   "bhakti",
    "bhakti yoga":                    "bhakti",
    "bheda bhava":                    "ego",
    "brahma jnana":                   "jnana",
    "brahma nirvana":                 "liberation",
    "brahma vidya":                   "jnana",
    "daksinamurti":                   "guru_silence",
    "deepam":                         "grace_attraction",
    "dehatma buddhi":                 "self_identity",
    "dispassion":                     "vairagya",
    "drishti-srishti vada":           "jnana",
    "ekatma vivekam":                 "self_identity",
    "enlightenment":                  "liberation",
    "giripradakshina":                "grace_attraction",
    "grace":                          "guru_silence",
    "guhesa":                         "self_identity",
    "hatapranayama":                  "pranayama",
    "hatha pranayama":                "pranayama",
    "hatha yoga":                     "sadhana_type",
    "i-i":                            "self_identity",
    "i thought":                      "self_identity",
    "ishta devata":                   "bhakti",
    "jagrat":                         "state_experience",
    "japas":                          "sadhana_type",
    "jivanmukta":                     "liberation",
    "jivatma":                        "self_identity",
    "jivatman":                       "self_identity",
    "jnana marga":                    "jnana",
    "jnana mata":                     "jnana",
    "jnana yoga":                     "jnana",
    "karma marga":                    "karma_yoga",
    "karma yoga":                     "karma_yoga",
    "karthigai":                      "grace_attraction",
    "kevala nirvikalpa samadhi":      "state_experience",
    "kumbhakam":                      "pranayama",
    "lord of the cave":               "self_identity",
    "mahanirvana":                    "liberation",
    "mahasamadhi":                    "liberation",
    "manana":                         "sadhana_type",
    "manonasa":                       "state_experience",
    "manolaya":                       "state_experience",
    "mantra":                         "sadhana_type",
    "mantras":                        "sadhana_type",
    "meditation":                     "sadhana_type",
    "mumukshu":                       "sadhana_type",
    "mumuksu":                        "sadhana_type",
    "nididhyasana":                   "sadhana_type",
    "nidra":                          "state_experience",
    "nishkama karma":                 "karma_yoga",
    "parabhakti":                     "bhakti",
    "paramatma":                      "self_identity",
    "paramatman":                     "self_identity",
    "puja":                           "bhakti",
    "pure consciousness":             "self_identity",
    "raja yoga":                      "sadhana_type",
    "real nature":                    "self_identity",
    "sadhakas":                       "sadhana_type",
    "sadhanas":                       "sadhana_type",
    "sage":                           "post_liberation",
    "sahaja nirvikalpa samadhi":      "state_experience",
    "sahaja samadhi":                 "state_experience",
    "sanchita":                       "ego",
    "sat sangam":                     "guru_silence",
    "sat-sangam":                     "guru_silence",
    "satsangh":                       "guru_silence",
    "sattvic":                        "diet_body",
    "sattvik":                        "diet_body",
    "sattvika":                       "diet_body",
    "self-enquiry":                   "vichara",
    "sraddha":                        "guru_silence",
    "sravana":                        "sadhana_type",
    "stillness":                      "state_experience",
    "surrender":                      "bhakti",
    "sushupti":                       "state_experience",
    "true nature":                    "self_identity",
    "upanishads":                     "composition",
    "vairagya purusha":               "vairagya",
    "vicara marga":                   "vichara",
    "vichara marga":                  "vichara",
    "videhamukti":                    "liberation",
    "viparita bhavana":               "ego",
    "vivekachudamani":                "composition",
    "vivekacudamani":                 "vairagya",
    "who am i":                       "vichara",
    "yoga nidra":                     "state_experience",

    # ── places ────────────────────────────────────────────────────────────
    "ashram":                         "place",
    "asrama":                         "place",
    "asramam":                        "place",
    "cave":                           "place",
    "ekantavasam":                    "place",
    "guhavasam":                      "place",
    "hill":                           "place",
    "patala-lingam":                  "place",
    "ramanasramam":                   "place",
    "skandasramam":                   "place",
    "shrine":                         "place",
    "sri ramanasramam":               "place",
    "tiruvannamalai":                 "place",
    "virupaksa":                      "place",
    "virupaksha cave":                "place",

    # ── people ────────────────────────────────────────────────────────────
    "adi sankara":                    "person",
    "anandan":                        "person",
    "annamalai swami":                "person",
    "arthur osborne":                 "person",
    "b. v. narasimha swami":          "person",
    "bhagavan":                       "person",
    "brahmin":                        "person",
    "chaganlal v. yogi":              "person",
    "daivarata":                      "person",
    "desurammal":                     "person",
    "devaraja mudaliar":              "person",
    "echammal":                       "person",
    "eleanor pauline noye":           "person",
    "frank humphreys":                "person",
    "framji dorabji":                 "person",
    "g. ramaswami pillai":            "person",
    "gambhiram seshayya":             "person",
    "ganapathi muni":                 "person",
    "ganapati muni":                  "person",
    "h. c. khanna":                   "person",
    "jagadisa shastri":               "person",
    "janaki mata":                    "person",
    "k. k. nambiar":                  "person",
    "k. lakshmana sarma (who)":       "person",
    "kavyakantha ganapati muni":      "person",
    "krishna bhikshu":                "person",
    "kunju swami":                    "person",
    "lakshmana swami":                "person",
    "lokammal":                       "person",
    "major chadwick":                 "person",
    "manavasi ramaswami iyer":        "person",
    "masthan swami":                  "person",
    "maurice frydman":                "person",
    "meenakshiammal":                 "person",
    "mother azhagammal":              "person",
    "mudaliar paati":                 "person",
    "munagala venkataramiah":         "person",
    "muruganar":                      "person",
    "n. balarama reddiar":            "person",
    "nagalakshmi":                    "person",
    "nataraja":                       "person",
    "niranjanananda swami (chinna swami)": "person",
    "palani swami":                   "person",
    "papaji":                         "person",
    "paul brunton":                   "person",
    "perumal swami":                  "person",
    "prof. g. v. subbaramayya":       "person",
    "prof. n. r. krishnamurthy iyer": "person",
    "raja iyer":                      "person",
    "ramakrishna swami":              "person",
    "ramanatha brahmachari":          "person",
    "ratnammal":                      "person",
    "robert adams":                   "person",
    "s. doraiswamy iyer":             "person",
    "s. s. cohen":                    "person",
    "saab jaan":                      "person",
    "sadhu brahmaniam":               "person",
    "sadhu natanananda":              "person",
    "sampurnammal":                   "person",
    "sankara":                        "person",
    "sankarammal":                    "person",
    "santhammal":                     "person",
    "shankara":                       "person",
    "shankaracharya":                 "person",
    "sivananda swami":                "person",
    "sivaprakasam pillai":            "person",
    "sivarama reddiar":               "person",
    "sri niranjanananda swami":       "person",
    "sub-registrar narayana iyer":    "person",
    "subbalakshmiammal":              "person",
    "suddhananda bharati":            "person",
    "suri nagamma":                   "person",
    "svami":                          "person",
    "swami":                          "person",
    "swami madhavtirtha":             "person",
    "t. k. sundaresa iyer":           "person",
    "t. p. ramachandra iyer":         "person",
    "vaikuntavasar":                  "person",
    "venkatesa shastri":              "person",
    "vilacheri ranga iyer":           "person",
    "viswanatha swami":               "person",
    "wolter keers":                   "person",
    "yogi ramiah":                    "person",
    "yogi ramsuratkumar":             "person",

    # ── compositions / texts ──────────────────────────────────────────────
    "advaita":                        "composition",
    "advaita vedanta":                "composition",
    "anma-viddai":                    "composition",
    "appala pattu":                   "composition",
    "appalam song":                   "composition",
    "ashtavakra gita":                "composition",
    "ashtavakra-gita":                "composition",
    "atma bodha":                     "composition",
    "atma bodham":                    "composition",
    "atma sakshatkara":               "composition",
    "bhagavad gita saram":            "composition",
    "bhagavata":                      "composition",
    "brahma vidya":                   "composition",
    "dakshinamurti stotra":           "composition",
    "devikalottara":                  "composition",
    "drik drisya viveka":             "composition",
    "ekatma panchakam":               "composition",
    "essence of instruction":         "composition",
    "essence of the bhagavad gita":   "composition",
    "five hymns":                     "composition",
    "five verses on the oneness of self": "composition",
    "forty verses on reality":        "composition",
    "hastamalaka stotra":             "composition",
    "introduction to vivekachudamani": "composition",
    "kaivalyanavanitam":              "composition",
    "katha upanishad":                "composition",
    "nan ar":                         "composition",
    "nan yar":                        "composition",
    "panchadasi":                     "composition",
    "pancharatnam":                   "composition",
    "periyapuranam":                  "composition",
    "ramana-gita":                    "composition",
    "self-knowledge":                 "composition",
    "slokas":                         "composition",
    "solitary verses of instruction": "composition",
    "song on the science of self":    "composition",
    "sri chakra":                     "composition",
    "supplement to forty verses on reality": "composition",
    "ulladu narpadu":                 "composition",
    "ulladu narpadu anubandham":      "composition",
    "upadesa saram":                  "composition",
    "upadesa undiyar":                "composition",
    "upanishadic":                    "composition",
    "upanishads":                     "composition",
    "vasistham":                      "composition",
    "veda parayana":                  "composition",
    "veda-rishis":                    "composition",
    "vedanta":                        "composition",
    "vedanta chudamani":              "composition",
    "vedanta sastra":                 "composition",
    "vedantic":                       "composition",
    "vedas":                          "composition",
    "vichara mani mala":              "composition",
    "vivekachudamani":                "composition",
    "vivekachudamani avataraika":     "composition",
    "who am i?":                      "composition",
    "yajur veda":                     "composition",
}

# ── Collection → payload theme field ─────────────────────────────────────────
COLLECTION_THEME_FIELD: Dict[str, str] = {
    "ramana_life":          "themes",
    "self_enquiry":         "question_type",
    "arunachala_teachings": "themes",
    "ramana_compositions":  "composition",
    "ramana_teachings":     "themes",
}

# ── question_type inference signals (self_enquiry collection) ─────────────────
QTYPE_SIGNALS: Dict[str, List[str]] = {
    "definition":       ["what is", "what are", "define", "meaning of", "means"],
    "relation":         ["difference between", "how does", "compare", "distinguish"],
    "causality":        ["why", "cause", "reason", "source of", "how does it"],
    "reconciliation":   ["contradict", "same as", "consistent", "reconcile", "both be true",
                         "but bhagavan said", "how can"],
    "scriptural":       ["scripture", "text", "upanishad", "where does bhagavan",
                         "which text", "authority"],
    "eschatological":   ["after death", "rebirth", "reincarnation", "what happens when"],
    "post_liberation":  ["jivanmukta", "videhamukti", "after liberation", "jnani suffer",
                         "jnani experience"],
    "state_experience": ["samadhi", "turiya", "deep sleep", "what happens in",
                         "experience during"],
    "injunction":       ["how to", "how do i", "how should i", "what should i",
                         "how to practise"],
    "analogy":          ["example", "analogy", "like what", "similar to", "illustrate"],
    "dialectical":      ["wrong", "refute", "argue against", "buddhism", "sankhya"],
    "biographical":     ["who was", "when did", "what happened", "where was"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Tokeniser
# ─────────────────────────────────────────────────────────────────────────────
def _tokenise(text: str) -> List[str]:
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return [t for t in text.split() if t]


# ─────────────────────────────────────────────────────────────────────────────
# Query Analyser
# ─────────────────────────────────────────────────────────────────────────────
class QueryAnalyser:
    def __init__(self):
        self._sorted_kws = sorted(DOMAIN_KEYWORDS.keys(), key=len, reverse=True)

    def extract_keywords(self, query: str) -> List[str]:
        query_lower = query.lower()
        found = []
        for kw in self._sorted_kws:
            if kw in query_lower and kw not in found:
                found.append(kw)
        return found

    def infer_question_type(self, query: str) -> Optional[str]:
        query_lower = query.lower()
        for qtype, signals in QTYPE_SIGNALS.items():
            if any(s in query_lower for s in signals):
                return qtype
        return None

    def infer_life_phase(self, query: str) -> Optional[str]:
        query_lower = query.lower()
        phase_map = {
            "advent_family":      ["sundaram iyer", "sundaram", "pramadi", "venkateswara",
                                   "nayana", "child", "lady poor"],
            "childhood":          ["childhood", "dindigul", "brothers", "deep sleep",
                                   "water bed"],
            "early_life":         ["wahab", "vaigai", "soola tirtham", "boyhood", "tiruchuli",
                                   "river", "bathe", "koundinya", "rathnamma"],
            "pre_awakening":      ["grammar", "lesson", "punished", "venkataraman",
                                   "periapuranam", "sekkizhar", "courage", "earlier janma"],
            "awakening":          ["farewell", "maulvi", "tindivanam", "tiruvannamalai station",
                                   "tiruvannamalai", "tirukkoilur", "great journey",
                                   "1896", "death experience", "madurai"],
            "initiation":         ["tonsure", "sacred thread", "barber",
                                   "silence characteristic"],
            "tapas_austerities":  ["pathala", "cellar", "gurumurtam", "austerity", "ants",
                                   "tambiran", "tamarind trees", "tapas", "austerities",
                                   "thieves", "begging", "beg food", "nelliappa iyer",
                                   "alagamma", "place of tapas"],
            "hill_years":         ["virupaksha", "virupaksha cave", "cave", "hill",
                                   "skandasramam", "mango tree", "teertham", "palaniswami",
                                   "seshadri", "seshadri swami", "paradesi", "maunaswami",
                                   "preparation", "seclusion"],
            "teaching_years":     ["vichara sangraha", "seshayya", "commencement",
                                   "instructions"],
            "ashram":             ["ashram", "ramanasramam", "daily routine", "vimanam",
                                   "linga", "yagasala", "mahakumbhabhishekam", "consecration",
                                   "rudram", "athi rudram", "susila", "sundaram anna",
                                   "kitchen", "cooking"],
            "animals_nature":     ["lakshmi", "cow", "pethan", "sivacharya", "dog",
                                   "cashew nuts", "squirrels"],
            "disciples_devotees": ["devotee", "disciple", "paul brunton", "echammal",
                                   "reddiyar", "nayanar", "mudaliar"],
            "inner_life":         ["equality", "jubilee", "questioner", "god reality",
                                   "silence inner"],
            "mahasamadhi":        ["mahasamadhi", "maha nirvana", "1950", "tumour", "passing",
                                   "nirvana", "police", "dropped"],
        }
        for phase, signals in phase_map.items():
            if any(s in query_lower for s in signals):
                return phase
        return None

    def infer_composition(self, query: str) -> Optional[str]:
        query_lower = query.lower()
        comp_map = {
            "Self-Enquiry (Vichara Sangraham)":
                ["vichara sangraham", "vichara sangraha", "egoity"],
            "Who Am I? (Nan Yar)":
                ["who am i", "nan yar", "quiescent", "impressions", "residual"],
            "Spiritual Instruction (Upadesa Manjari)":
                ["upadesa manjari", "spiritual instruction"],
            "Marital Garland of Letters (Akshara Mana Malai)":
                ["aksharamanamalai", "akshara mana malai", "marital garland",
                 "marriage garland"],
            "Necklet of Nine Gems (Navamani Malai)":
                ["navamani malai", "necklet nine gems", "nine gems"],
            "Eleven Verses to Arunachala":
                ["eleven verses", "eleven stanzas"],
            "Eight Stanzas to Arunachala (Ashtakam)":
                ["ashtakam", "eight stanzas"],
            "Arunachala Pancharatna (Five Gems)":
                ["pancharatna", "five gems"],
            "Reality in Forty Verses (Ulladu Narpadu)":
                ["ulladu narpadu", "forty verses", "reality forty", "narpadu"],
            "Reality in Forty Verses — Supplement":
                ["ulladu narpadu supplement", "forty verses supplement"],
            "Five Verses on the Self (Ekatma Panchakam)":
                ["ekatma panchakam", "five verses self", "panchakam"],
            "Song of the Poppadum":
                ["poppadum", "song poppadum"],
            "Self-Knowledge (Miscellaneous Verses)":
                ["miscellaneous verses", "self knowledge verses"],
            "The Song Celestial (Bhagavad Gita selections)":
                ["bhagavad gita", "song celestial", "arjuna", "bharata"],
            "Atma Sakshatkara":
                ["atma sakshatkara", "sakshatkara"],
            "Devikalottara":
                ["devikalottara"],
            "Dakshinamurti Stotra":
                ["dakshinamurti stotra", "dakshinamurti"],
            "Hastamalaka Stotra":
                ["hastamalaka"],
            "Atma Bodha":
                ["atma bodha", "upadhis"],
            "Vivekachudamani":
                ["vivekachudamani"],
            "Drik Drisya Viveka":
                ["drik drisya viveka", "drisya", "paramarthika"],
            "Vichara Mani Mala":
                ["vichara mani mala", "nescience"],
        }
        for comp, signals in comp_map.items():
            if any(s in query_lower for s in signals):
                return comp
        return None

    def build_boosted_tokens(
        self,
        query: str,
        keywords: List[str],
        boost_weight: int = 3,
    ) -> List[str]:
        base_tokens = _tokenise(query)
        base_set    = set(base_tokens)
        boosted     = list(base_tokens)
        for kw in keywords:
            kw_tokens = _tokenise(kw)
            # Only boost tokens not already present in the base query.
            # Prevents 4x inflation on keyword-only queries where every
            # keyword token is already in base_tokens.
            new_tokens = [t for t in kw_tokens if t not in base_set]
            if new_tokens:
                boosted.extend(new_tokens * boost_weight)
        return boosted


# ─────────────────────────────────────────────────────────────────────────────
# Reciprocal Rank Fusion
# ─────────────────────────────────────────────────────────────────────────────
def _reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[str, float, Dict]]],
    k: int = 60,
) -> List[Dict]:
    scores:   Dict[str, float] = {}
    payloads: Dict[str, Dict]  = {}

    for ranked in ranked_lists:
        for rank, (doc_id, _score, payload) in enumerate(ranked, start=1):
            scores[doc_id]   = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            payloads[doc_id] = payload

    merged = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return [
        {"id": doc_id, "rrf_score": scores[doc_id], **payloads[doc_id]}
        for doc_id in merged
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Qdrant client singleton
# ─────────────────────────────────────────────────────────────────────────────
_client: QdrantClient | None = None


def _get_client() -> QdrantClient:
    global _client
    if _client is None:
        local_path = getattr(cfg, "qdrant_local_path", "")
        if local_path:
            logger.info("Opening Qdrant local storage at %s", local_path)
            _client = QdrantClient(path=local_path)
        else:
            logger.info("Connecting to Qdrant at %s:%d", cfg.qdrant_host, cfg.qdrant_port)
            _client = QdrantClient(
                host=cfg.qdrant_host,
                port=cfg.qdrant_port,
                timeout=30,
                check_compatibility=False,
            )
        _verify_collections(_client)
    return _client


def _verify_collections(client: QdrantClient) -> None:
    existing = {c.name for c in client.get_collections().collections}
    for col in cfg.qdrant_collections:
        if col not in existing:
            logger.warning("Collection '%s' not found in Qdrant!", col)
        else:
            logger.info("Collection '%s' ✓", col)


@lru_cache(maxsize=1)
def _get_analyser() -> QueryAnalyser:
    return QueryAnalyser()


# ── Life-phase → book_title mapping (ramana_life lacks life_phase field) ──────
_LIFE_PHASE_BOOKS: Dict[str, List[str]] = {
    "advent_family":      ["Ramana Leela", "Self-Realization"],
    "childhood":          ["Ramana Leela", "Self-Realization"],
    "early_life":         ["Ramana Leela", "Self-Realization"],
    "pre_awakening":      ["Ramana Leela", "Self-Realization"],
    "awakening":          ["Ramana Leela", "Self-Realization"],
    "initiation":         ["Ramana Leela", "Self-Realization"],
    "tapas_austerities":  ["Ramana Leela", "Self-Realization", "Cherished Memories"],
    "hill_years":         ["Ramana Leela", "Self-Realization", "Path of Self-Knowledge"],
    "teaching_years":     ["Talks with Sri Ramana Maharshi", "Day by Day with Bhagavan"],
    "ashram":             ["Letters from Sri Ramanasramam", "At the Feet of Bhagavan",
                           "Day by Day with Bhagavan"],
    "animals_nature":     ["Letters from Sri Ramanasramam", "Cherished Memories"],
    "disciples_devotees": ["Letters from Sri Ramanasramam", "At the Feet of Bhagavan",
                           "Cherished Memories", "GVS Reminiscences"],
    "inner_life":         ["Guru Ramana: Memories and Notes", "Day by Day with Bhagavan"],
    "mahasamadhi":        ["Ramana Leela", "Self-Realization",
                           "Letters from Sri Ramanasramam"],
}

# ── Composition → book_title mapping (ramana_compositions lacks composition field)
_COMPOSITION_BOOKS: Dict[str, List[str]] = {
    "Self-Enquiry (Vichara Sangraham)":               ["Collected Works of Ramana Maharshi"],
    "Who Am I? (Nan Yar)":                            ["Collected Works of Ramana Maharshi",
                                                       "Words of Grace"],
    "Spiritual Instruction (Upadesa Manjari)":        ["Words of Grace",
                                                       "Collected Works of Ramana Maharshi"],
    "Marital Garland of Letters (Akshara Mana Malai)": ["Akshara Manamalai",
                                                        "Collected Works of Ramana Maharshi"],
    "Necklet of Nine Gems (Navamani Malai)":          ["Collected Works of Ramana Maharshi"],
    "Eleven Verses to Arunachala":                    ["Collected Works of Ramana Maharshi"],
    "Eight Stanzas to Arunachala (Ashtakam)":         ["Collected Works of Ramana Maharshi"],
    "Arunachala Pancharatna (Five Gems)":             ["Collected Works of Ramana Maharshi"],
    "Reality in Forty Verses (Ulladu Narpadu)":       ["Collected Works of Ramana Maharshi"],
    "Reality in Forty Verses \u2014 Supplement":             ["Collected Works of Ramana Maharshi"],
    "Five Verses on the Self (Ekatma Panchakam)":    ["Collected Works of Ramana Maharshi"],
    "Song of the Poppadum":                           ["Collected Works of Ramana Maharshi"],
    "Self-Knowledge (Miscellaneous Verses)":          ["Collected Works of Ramana Maharshi"],
    "The Song Celestial (Bhagavad Gita selections)": ["Collected Works of Ramana Maharshi"],
    "Atma Sakshatkara":                               ["Collected Works of Ramana Maharshi"],
    "Devikalottara":                                  ["Collected Works of Ramana Maharshi"],
    "Dakshinamurti Stotra":                           ["Collected Works of Ramana Maharshi"],
    "Hastamalaka Stotra":                             ["Collected Works of Ramana Maharshi"],
    "Atma Bodha":                                     ["Collected Works of Ramana Maharshi"],
    "Vivekachudamani":                                ["Collected Works of Ramana Maharshi"],
    "Drik Drisya Viveka":                             ["Collected Works of Ramana Maharshi"],
    "Vichara Mani Mala":                              ["Collected Works of Ramana Maharshi"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Layer 1: Metadata pre-filter
# ─────────────────────────────────────────────────────────────────────────────
def _build_filter(
    collection: str,
    query: str,
    keywords: List[str],
    analyser: QueryAnalyser,
) -> Optional[rest.Filter]:
    conditions = []

    if collection == "self_enquiry":
        qtype = analyser.infer_question_type(query)
        if qtype:
            conditions.append(rest.FieldCondition(
                key="question_type",
                match=rest.MatchValue(value=qtype),
            ))
            logger.debug("[self_enquiry] filter: question_type=%s", qtype)

    elif collection == "ramana_life":
        phase = analyser.infer_life_phase(query)
        if phase:
            book_titles = _LIFE_PHASE_BOOKS.get(phase, [])
            if book_titles:
                conditions.append(rest.FieldCondition(
                    key="book_title",
                    match=rest.MatchAny(any=book_titles),
                ))
                logger.debug("[ramana_life] filter: book_title in %s (phase=%s)",
                             book_titles, phase)

    elif collection == "ramana_compositions":
        comp = analyser.infer_composition(query)
        if comp:
            book_titles = _COMPOSITION_BOOKS.get(comp, [])
            if book_titles:
                conditions.append(rest.FieldCondition(
                    key="book_title",
                    match=rest.MatchAny(any=book_titles),
                ))
                logger.debug("[ramana_compositions] filter: book_title in %s (comp=%s)",
                             book_titles, comp)

    elif collection in ("arunachala_teachings", "ramana_teachings"):
        theme_values = list({
            DOMAIN_KEYWORDS[kw] for kw in keywords
            if DOMAIN_KEYWORDS.get(kw) not in ("person", "place")
        })
        if theme_values:
            conditions.append(rest.FieldCondition(
                key="themes",
                match=rest.MatchAny(any=theme_values[:3]),
            ))
            logger.debug("[%s] filter: themes in %s", collection, theme_values[:3])

    return rest.Filter(must=conditions) if conditions else None


# ─────────────────────────────────────────────────────────────────────────────
# Layer 2: Dense search
# ─────────────────────────────────────────────────────────────────────────────
def _dense_search(
    client: QdrantClient,
    collection: str,
    dense_vec: List[float],
    pool_size: int,
    query_filter: Optional[rest.Filter],
    dense_vector_field: str,
) -> List[Dict]:
    try:
        results = client.query_points(
            collection_name=collection,
            query=dense_vec,
            using=dense_vector_field,
            limit=pool_size,
            with_payload=True,
            query_filter=query_filter,
        ).points

        # Auto-fallback if filter is too restrictive
        if query_filter and len(results) < pool_size // 2:
            logger.debug(
                "[%s] filter gave only %d results — retrying without filter",
                collection, len(results),
            )
            results = client.query_points(
                collection_name=collection,
                query=dense_vec,
                using=dense_vector_field,
                limit=pool_size,
                with_payload=True,
            ).points

        candidates = []
        for r in results:
            payload = r.payload or {}
            # Robust text extraction — handle all key variants used across collections
            text = (
                payload.get("text")
                or payload.get("chunk")
                or payload.get("chunk_text")
                or payload.get("content")
                or ""
            )
            candidates.append({
                "id":          f"{collection}::{r.id}",
                "point_id":    r.id,
                "collection":  collection,
                "dense_score": r.score,
                "text":        text,
                "payload": {
                    k: v for k, v in payload.items()
                    if k not in ("text", "chunk", "chunk_text", "dense", "bm42", "sparse")
                },
            })
        logger.debug("[%s] dense pool: %d candidates", collection, len(candidates))
        return candidates

    except Exception as e:
        logger.error("[%s] dense search failed: %s", collection, e)
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Layer 3: Keyword-boosted BM25
# ─────────────────────────────────────────────────────────────────────────────
def _bm25_rank(
    boosted_tokens: List[str],
    candidates: List[Dict],
) -> List[Tuple[str, float, Dict]]:
    if not candidates or not boosted_tokens:
        return [(c["id"], 0.0, c) for c in candidates]

    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        logger.warning(
            "rank-bm25 not installed — skipping BM25 layer. Run: pip install rank-bm25"
        )
        return [(c["id"], 0.0, c) for c in candidates]

    tokenised_corpus = [_tokenise(c["text"]) for c in candidates]
    bm25   = BM25Okapi(tokenised_corpus)
    scores = bm25.get_scores(boosted_tokens)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [(c["id"], float(score), c) for score, c in ranked]


# ─────────────────────────────────────────────────────────────────────────────
# Layer 4: Metadata tag match rank
# ─────────────────────────────────────────────────────────────────────────────
def _metadata_rank(
    keywords: List[str],
    candidates: List[Dict],
    collection: str,
) -> List[Tuple[str, float, Dict]]:
    """
    Bonus rank: chunks whose stored payload tags match detected keyword
    concepts score higher. No penalty for non-matching chunks.

    ramana_life:  `themes` list now contains canonical life-phase concept
                  keys (e.g. "awakening", "tapas_austerities") set by
                  tagger.py from aligned LIFE_THEMES keys. These match
                  the life-phase concept vocabulary added to DOMAIN_KEYWORDS,
                  so the primary tag-match path now works for ramana_life.
                  Fallback to book_title + chapter_title + life_phase text
                  overlap is retained for chunks whose themes list is empty.

    ramana_compositions: `composition` field (string) is matched against
                  keywords that resolve to the "composition" concept.
    """
    theme_field      = COLLECTION_THEME_FIELD.get(collection, "themes")
    keyword_concepts = {DOMAIN_KEYWORDS.get(kw) for kw in keywords} - {None}

    scored = []
    for c in candidates:
        payload     = c.get("payload", {})
        match_count = 0.0

        if collection == "ramana_compositions":
            # theme_field = "composition" -> single string value
            comp_val = payload.get("composition", "")
            if comp_val and "composition" in keyword_concepts:
                match_count = 1.0
            # Also check section_id for verse-level specificity
            section = payload.get("section_id", "").lower()
            if section and any(kw in section for kw in keywords):
                match_count += 0.5

        else:
            # All other collections: theme_field -> list of concept strings
            tags = payload.get(theme_field, [])
            if isinstance(tags, str):
                tags = [tags] if tags else []

            match_count = float(sum(1 for t in tags if t in keyword_concepts))

            # Fallback: chunk has no tags (e.g. ingested without tagger)
            # Score by keyword overlap with metadata text fields.
            if match_count == 0.0 and not tags:
                meta_text = (
                    payload.get("book_title",    "") + " " +
                    payload.get("chapter_title", "") + " " +
                    payload.get("life_phase",    "")
                ).lower()
                if meta_text.strip():
                    match_count = sum(
                        0.5 for kw in keywords if kw in meta_text
                    )

        scored.append((c["id"], match_count, c))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


# ─────────────────────────────────────────────────────────────────────────────
# Per-collection 4-layer search
# ─────────────────────────────────────────────────────────────────────────────
def _search_collection(
    client: QdrantClient,
    collection: str,
    query: str,
    dense_vec: List[float],
    keywords: List[str],
    analyser: QueryAnalyser,
    top_k: int,
    pool_factor: int = 4,
    dense_vector_field: str = "dense",
) -> List[Tuple[str, float, Dict]]:
    pool_size    = top_k * pool_factor
    query_filter = _build_filter(collection, query, keywords, analyser)
    candidates   = _dense_search(
        client, collection, dense_vec, pool_size, query_filter, dense_vector_field
    )

    if not candidates:
        return []

    boosted_tokens  = analyser.build_boosted_tokens(query, keywords, boost_weight=3)
    dense_tuples    = [(c["id"], c["dense_score"], c) for c in
                       sorted(candidates, key=lambda c: c["dense_score"], reverse=True)]
    bm25_tuples     = _bm25_rank(boosted_tokens, candidates)
    metadata_tuples = _metadata_rank(keywords, candidates, collection)

    fused = _reciprocal_rank_fusion([dense_tuples, bm25_tuples, metadata_tuples])
    return [(d["id"], d["rrf_score"], d) for d in fused[:top_k]]


# ─────────────────────────────────────────────────────────────────────────────
# Dynamic collection router
# ─────────────────────────────────────────────────────────────────────────────

# Concept → per-collection score increment
_CONCEPT_WEIGHTS: Dict[str, Dict[str, float]] = {
    "ramana_life": {
        "person":               3.0,
        "place":                2.0,
        "devotion_longing":     0.5,
    },
    "self_enquiry": {
        "vichara":              3.0,
        "ego":                  1.5,
        "self_identity":        1.0,
        "consciousness":        1.0,
        "state_experience":     1.5,
        "post_liberation":      1.5,
        "liberation":           1.0,
        "jnana":                1.0,
    },
    "arunachala_teachings": {
        "grace_attraction":     3.0,
        "devotion_longing":     2.5,
        "guru_silence":         2.0,
        "place":                1.5,
        "bhakti":               1.0,
        "vairagya":             0.5,
    },
    "ramana_compositions": {
        "composition":          4.0,
    },
    "ramana_teachings": {
        "self_identity":        1.5,
        "ego":                  1.0,
        "liberation":           1.5,
        "jnana":                1.5,
        "bhakti":               1.5,
        "karma_yoga":           2.0,
        "pranayama":            2.0,
        "sadhana_type":         2.0,
        "vairagya":             1.5,
        "state_experience":     1.0,
        "consciousness":        1.0,
        "diet_body":            2.0,
        "guru_silence":         1.0,
    },
}

# qtype → per-collection score bonus
_QTYPE_COLLECTION_BONUS: Dict[str, Dict[str, float]] = {
    "biographical":     {"ramana_life":          3.0},
    "injunction":       {"self_enquiry":         2.0, "ramana_teachings":    1.5},
    "definition":       {"self_enquiry":         2.0, "ramana_teachings":    1.0},
    "relation":         {"self_enquiry":         2.0},
    "causality":        {"self_enquiry":         1.5, "ramana_teachings":    1.0},
    "reconciliation":   {"self_enquiry":         2.5},
    "scriptural":       {"ramana_compositions":  2.0, "self_enquiry":        1.0},
    "eschatological":   {"self_enquiry":         2.5, "ramana_teachings":    1.0},
    "post_liberation":  {"self_enquiry":         2.5, "ramana_teachings":    1.0},
    "state_experience": {"self_enquiry":         2.0, "ramana_teachings":    1.5},
    "analogy":          {"self_enquiry":         1.5, "ramana_teachings":    1.0},
    "dialectical":      {"self_enquiry":         2.0, "ramana_compositions": 1.0},
}

_FALLBACK_COLLECTIONS = ["self_enquiry", "ramana_teachings"]


def _score_collections(
    keywords: List[str],
    analyser: QueryAnalyser,
    query: str,
    all_collections: List[str],
    top_n: int = 2,
) -> List[str]:
    """
    Score every collection using keyword concepts + qtype/phase/composition signals.
    Returns the names of the top_n highest-scoring collections.
    """
    scores: Dict[str, float] = {col: 0.0 for col in all_collections}

    # 1. Accumulate concept weights from detected keywords
    for kw in keywords:
        concept = DOMAIN_KEYWORDS.get(kw)
        if not concept:
            continue
        for col in all_collections:
            scores[col] += _CONCEPT_WEIGHTS.get(col, {}).get(concept, 0.0)

    # 2. Composition name matched → strongly route to compositions
    if analyser.infer_composition(query):
        scores["ramana_compositions"] = scores.get("ramana_compositions", 0.0) + 4.0

    # 3. Life-phase matched → strongly route to life
    if analyser.infer_life_phase(query):
        scores["ramana_life"] = scores.get("ramana_life", 0.0) + 3.0

    # 4. Question-type bonus
    qtype = analyser.infer_question_type(query)
    if qtype and qtype in _QTYPE_COLLECTION_BONUS:
        for col, bonus in _QTYPE_COLLECTION_BONUS[qtype].items():
            if col in scores:
                scores[col] += bonus

    logger.info("Collection scores: %s", {c: round(s, 2) for c, s in scores.items()})

    # Sort descending, pick top_n
    ranked   = sorted(scores.keys(), key=lambda c: scores[c], reverse=True)
    selected = ranked[:top_n]

    # Fallback: zero signal on everything → use broad defaults
    if all(scores[c] == 0.0 for c in selected):
        logger.info("No collection signal — fallback: %s", _FALLBACK_COLLECTIONS)
        return _FALLBACK_COLLECTIONS

    logger.info("Selected collections (top %d): %s", top_n, selected)
    return selected


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — AtmicEmbeddingv1 dot-product reranker
# ─────────────────────────────────────────────────────────────────────────────
# Fetches chunk embeddings already stored in Qdrant — zero extra embedding cost.
# Blends cosine similarity with normalised RRF score:
#   final_score = alpha * cosine_sim + (1 - alpha) * rrf_norm
# The retrieval pool is widened to rerank_pool_k (default 12) before this runs.

def _fetch_stored_vectors(
    client: QdrantClient,
    collection: str,
    point_ids: List[Any],
    dense_vector_field: str,
) -> Dict[Any, List[float]]:
    """Fetch stored dense vectors for a list of point IDs. Returns {point_id: vector}."""
    if not point_ids:
        return {}
    try:
        results = client.retrieve(
            collection_name=collection,
            ids=point_ids,
            with_vectors=[dense_vector_field],
            with_payload=False,
        )
        out: Dict[Any, List[float]] = {}
        for r in results:
            vec = None
            if isinstance(r.vector, dict):
                vec = r.vector.get(dense_vector_field)
            elif isinstance(r.vector, list):
                vec = r.vector
            if vec:
                out[r.id] = vec
        return out
    except Exception as e:
        logger.warning("[rerank] Vector fetch failed for %s: %s", collection, e)
        return {}


def _cosine_sim(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two equal-length float lists."""
    import math
    dot    = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _rerank_chunks(
    client: QdrantClient,
    chunks: List[Dict],
    query_vec: List[float],
    dense_vector_field: str,
    alpha: float = 0.6,
) -> List[Dict]:
    """
    Rerank chunks using stored Qdrant embeddings + cosine similarity.
    final_score = alpha * cosine_sim + (1 - alpha) * rrf_norm
    RRF scores are normalised to [0, 1] within the candidate set before blending.
    Chunks without a retrievable vector fall back to RRF rank only (cosine_sim=0).
    """
    if not chunks:
        return chunks

    # Group point_ids by collection for batched vector fetch
    by_collection: Dict[str, List[Any]] = {}
    for c in chunks:
        col = c.get("collection", "")
        pid = c.get("point_id")
        if pid is not None and col:
            by_collection.setdefault(col, []).append(pid)

    stored: Dict[str, Dict[Any, List[float]]] = {}
    for col, pids in by_collection.items():
        stored[col] = _fetch_stored_vectors(client, col, pids, dense_vector_field)

    # Normalise RRF scores to [0, 1]
    rrf_scores = [c.get("rrf_score", 0.0) for c in chunks]
    rrf_max    = max(rrf_scores) if rrf_scores else 1.0
    rrf_min    = min(rrf_scores) if rrf_scores else 0.0
    rrf_range  = rrf_max - rrf_min if rrf_max != rrf_min else 1.0

    reranked = []
    for c in chunks:
        col       = c.get("collection", "")
        pid       = c.get("point_id")
        chunk_vec = stored.get(col, {}).get(pid)

        if chunk_vec:
            cos = _cosine_sim(query_vec, chunk_vec)
        else:
            cos = 0.0
            logger.debug("[rerank] No stored vector for %s::%s — RRF-only", col, pid)

        rrf_norm    = (c.get("rrf_score", 0.0) - rrf_min) / rrf_range
        final_score = alpha * cos + (1.0 - alpha) * rrf_norm

        reranked.append({**c, "cosine_sim": round(cos, 6), "final_score": round(final_score, 6)})
        logger.debug(
            "[rerank] %s::%s  cos=%.4f  rrf_norm=%.4f  final=%.4f",
            col, pid, cos, rrf_norm, final_score,
        )

    reranked.sort(key=lambda x: x["final_score"], reverse=True)
    logger.info(
        "[rerank] top scores: %s",
        [round(c["final_score"], 4) for c in reranked[:6]],
    )
    return reranked


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Source-aware deduplication
# ─────────────────────────────────────────────────────────────────────────────
# Removes near-identical chunks from the same source_file before the final
# top-k slice. Operates on the post-rerank list so scores are already final.
# Two signals: exact 60-char text prefix match, and similar cosine_sim scores
# (within 0.05) from the same source — catches semantically near-duplicate chunks.

def _deduplicate_chunks(
    chunks: List[Dict],
    sim_threshold: float = 0.05,
) -> List[Dict]:
    """
    Drop near-duplicate chunks sharing the same source_file.
    The higher-scored chunk (earlier in the sorted list) always wins.
    """
    if len(chunks) <= 1:
        return chunks

    dropped: set = set()
    for i, c in enumerate(chunks):
        if c.get("id") in dropped:
            continue
        c_source = (c.get("payload", {}) or {}).get("source_file", "") or c.get("id", "")
        c_prefix = (c.get("text") or "").strip()[:60]
        c_cos    = c.get("cosine_sim", -1.0)

        for j in range(i + 1, len(chunks)):
            other = chunks[j]
            if other.get("id") in dropped:
                continue
            o_source = (other.get("payload", {}) or {}).get("source_file", "") or other.get("id", "")
            if c_source != o_source:
                continue

            o_prefix = (other.get("text") or "").strip()[:60]
            o_cos    = other.get("cosine_sim", -1.0)

            is_dup = (
                c_prefix == o_prefix                              # exact prefix match
                or (c_cos >= 0 and o_cos >= 0 and abs(c_cos - o_cos) < sim_threshold)
            )
            if is_dup:
                dropped.add(other.get("id"))
                logger.debug(
                    "[dedup] dropped %s (source=%s) near-dup of %s",
                    other.get("id"), o_source, c.get("id"),
                )

    result = [c for c in chunks if c.get("id") not in dropped]
    logger.info("[dedup] %d -> %d chunks after deduplication", len(chunks), len(result))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Public API — QdrantRetriever class
# ─────────────────────────────────────────────────────────────────────────────
class QdrantRetriever:
    """
    Class interface for the 4-layer hybrid retriever.
    Dynamic top-2 collection routing + per-collection 4-layer search + cross-collection RRF.
    """

    def __init__(self):
        self.client   = _get_client()
        self.analyser = _get_analyser()

    def retrieve(
        self,
        query: str,
        dense_vec: List[float],
    ) -> List[Dict[str, Any]]:
        """
        Dynamic top-2 collection routing + 4-layer hybrid retrieval.

        Step 0 — Score all 5 collections; select the best N (cfg.retrieval_top_n_collections).
        Steps 1-4 — Run the full 4-layer pipeline on those N collections.
        Step 5 — Cross-collection RRF to produce the final ranked list.

        Returns chunks with keys:
            { id, collection, score, rrf_score, text, chunk, payload, metadata }
        """
        keywords = self.analyser.extract_keywords(query)
        logger.info("Query keywords detected: %s", keywords)

        # ── Step 0: pick top-N collections dynamically ────────────────────
        top_n = getattr(cfg, 'retrieval_top_n_collections', 2)
        selected = _score_collections(
            keywords,
            self.analyser,
            query,
            cfg.qdrant_collections,
            top_n=top_n,
        )

        # ── Steps 1-4: search each selected collection ────────────────────
        # Widen the per-collection pool to rerank_pool_k so Stage 2 has
        # enough candidates to reorder. cfg.retrieval_top_k controls the
        # final slice after reranking and deduplication.
        rerank_pool_k = max(getattr(cfg, 'rerank_pool_k', 12), cfg.retrieval_top_k)
        all_ranked: List[List[Tuple[str, float, Dict]]] = []

        for collection in selected:
            try:
                ranked = _search_collection(
                    self.client,
                    collection,
                    query,
                    dense_vec,
                    keywords,
                    self.analyser,
                    rerank_pool_k,
                    pool_factor=cfg.bm25_pool_factor,
                    dense_vector_field=cfg.dense_vector_field,
                )
                if ranked:
                    all_ranked.append(ranked)
                    logger.debug("[%s] %d hits", collection, len(ranked))
            except Exception as e:
                logger.error("Retrieval failed for '%s': %s", collection, e)

        if not all_ranked:
            logger.warning("No chunks retrieved from selected collections — trying fallback.")
            for collection in cfg.qdrant_collections:
                if collection in selected:
                    continue
                try:
                    ranked = _search_collection(
                        self.client,
                        collection,
                        query,
                        dense_vec,
                        keywords,
                        self.analyser,
                        rerank_pool_k,
                        pool_factor=cfg.bm25_pool_factor,
                        dense_vector_field=cfg.dense_vector_field,
                    )
                    if ranked:
                        all_ranked.append(ranked)
                except Exception as e:
                    logger.error("Fallback retrieval failed for '%s': %s", collection, e)

        if not all_ranked:
            logger.warning("No chunks retrieved from any collection!")
            return []

        # ── Step 5: cross-collection RRF ──────────────────────────────────
        merged = _reciprocal_rank_fusion(all_ranked)
        pool   = merged[:rerank_pool_k]

        # Normalise to dict format — preserve point_id for Stage 2 vector fetch
        candidates = []
        for d in pool:
            text = d.get("text", "")
            meta = d.get("payload", {})
            candidates.append({
                "id":         d.get("id", ""),
                "point_id":   d.get("point_id"),   # needed by _rerank_chunks
                "collection": d.get("collection", "unknown"),
                "score":      round(d.get("rrf_score", 0.0), 6),
                "rrf_score":  round(d.get("rrf_score", 0.0), 6),
                "text":       text,
                "chunk":      text,      # alias for build_phi3_prompt()
                "payload":    meta,
                "metadata":   meta,      # alias for build_phi3_prompt()
            })

        # ── Stage 2: dot-product reranker ─────────────────────────────────
        reranked = _rerank_chunks(
            self.client,
            candidates,
            dense_vec,
            cfg.dense_vector_field,
            alpha=0.6,
        )

        # ── Stage 3: source-aware deduplication ───────────────────────────
        deduped = _deduplicate_chunks(reranked, sim_threshold=0.05)

        # Final top-k for prompt
        hits = deduped[:cfg.retrieval_top_k]

        logger.info(
            "Final: %d chunks from collections %s (pool=%d, post-dedup=%d)",
            len(hits), selected, len(candidates), len(deduped),
        )
        return hits


def format_context(hits: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks into a context string for the SLM."""
    parts = []
    for i, hit in enumerate(hits, 1):
        col   = hit.get("collection", "unknown").replace("_", " ").title()
        score = hit.get("score", 0.0)
        text  = hit.get("text", "")
        parts.append(f"[Chunk {i} | Source: {col} | Score: {score}]\n{text}")
    return "\n\n---\n\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Backward-compatible API for pipeline.py
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    collection: str
    source_file: str
    rrf_score: float = 0.0
    themes: list = field(default_factory=list)
    dense_rank: int = 0
    sparse_rank: int = 0


_retriever_instance: Optional[QdrantRetriever] = None


def get_client() -> QdrantClient:
    """Return a singleton Qdrant client."""
    return _get_client()


def retrieve(query: str, dense_vec: list[float]) -> list[RetrievedChunk]:
    """
    Backward-compatible entry point used by pipeline.py.
    Wraps QdrantRetriever and converts dict output to RetrievedChunk objects.

    [BUG C FIX] Hardened field extraction with explicit fallback chains to match
    the conventions used in build_phi3_prompt() and _chunk_to_dict():
      - text: hits["text"] ?? hits["chunk"] ?? ""
      - source_file: payload["source_file"] ?? payload["source"] ?? payload["file"] ?? "unknown"
      - rrf_score: hits["rrf_score"] ?? hits["score"] ?? 0.0
    Added type guard: if QdrantRetriever unexpectedly returns dicts instead of
    being wrapped, we log a warning and skip rather than letting AttributeError
    propagate silently into the broad except block in pipeline.py.
    """
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = QdrantRetriever()

    hits = _retriever_instance.retrieve(query, dense_vec)

    chunks = []
    for h in hits:
        # Type guard — hits must be dicts from QdrantRetriever
        if not isinstance(h, dict):
            logger.warning("retrieve(): unexpected non-dict hit type %s — skipping", type(h))
            continue

        meta = h.get("payload", {}) or {}
        if not isinstance(meta, dict):
            meta = {}

        # text: prefer "text", fall back to "chunk" alias
        text = h.get("text") or h.get("chunk") or ""

        # source_file: try common payload field names in order
        source_file = (
            meta.get("source_file")
            or meta.get("source")
            or meta.get("file")
            or h.get("source_file")
            or "unknown"
        )

        # rrf_score: prefer "rrf_score", fall back to "score"
        rrf_score = h.get("rrf_score") or h.get("score") or 0.0

        # themes: try payload "themes" list, then collection-specific field
        themes_raw = meta.get("themes", [])
        if isinstance(themes_raw, str):
            themes_raw = [themes_raw] if themes_raw else []
        if not themes_raw:
            coll = h.get("collection", "")
            theme_field = COLLECTION_THEME_FIELD.get(coll, "themes")
            alt = meta.get(theme_field, [])
            themes_raw = [alt] if isinstance(alt, str) and alt else (alt if isinstance(alt, list) else [])

        chunks.append(RetrievedChunk(
            chunk_id=str(h.get("id", "")),
            text=text,
            collection=h.get("collection", ""),
            source_file=source_file,
            rrf_score=float(rrf_score),
            themes=themes_raw,
        ))

    logger.info("Retrieved %d chunks (backward-compat wrapper)", len(chunks))
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval pipeline (upgrades/updates_for_Oct2.docx "Retrieval Specification")
#
#   Layer 1 (citation_retriever.py) — 0.7 Quoterv3 + 0.3 Embeddingv3 top 10
#       -> AtmicReRanker top 2; anchor C1; max 2 displayed.
#   Layer 2 (chunk_retriever.py)    — anchor-biased top 10 + anchor-blind top 5
#       -> AtmicReRanker over the 15, plus the top Bhagavan-words chunk:
#       single-turn: 2 reranked + Bhagavan chunk (else 3 reranked)
#       multi-turn : 1 reranked + Bhagavan chunk (else 2) + ledger as 3rd chunk
#
# The Qdrant collections (QdrantRetriever above) are no longer part of this flow.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunkV2:
    chunk_id: str
    text: str
    collection: str
    source_file: str
    rrf_score: float = 0.0
    themes: list = field(default_factory=list)
    dense_rank: int = 0
    sparse_rank: int = 0
    step2_score: float = 0.0      # Layer-2 candidate score (biased: 0.5/0.4/0.1 blend; blind: RRF)
    rerank_score: float = 0.0     # AtmicReRanker score in [0, 1]
    book_bonus: float = 0.0       # cfg.chunk_book_boost for the boosted source books (ordering only)
    origin: str = "layer2"        # "layer2" | "question" (a follow-up's own-question passage) | "history" | "ledger"
    is_ledger: bool = False
    # ── retrievals-table fields (db.PipelineLogger.log_retrieval reads via getattr) ──
    layer: int = 2
    rank: int = 0
    corpus: str = ""              # bhagavan | anchor_biased | anchor_blind | ledger
    query_passage_score: float = 0.0
    passage_passage_score: float = 0.0
    bhagavan_flag: bool = False
    multi_turn_flag: bool = False
    display_text: str = ""        # source-panel text when it differs from the prompt text (ledger "...")
    source_label: str = ""        # untagged header, shown on the frontend source chips
    header: str = ""              # book / chapter / narrator line, shown above the text in the prompt only


    @property
    def score(self) -> float:
        """What Layer-2 passages are ordered by: the rerank score plus the source-book bonus."""
        return self.rerank_score + self.book_bonus


def book_bonus(header: str, factual: bool) -> float:
    """Teaching questions favour Talks, Day by Day and In His Own Words; factual ones Self-Realisation and Ramana Leela."""
    books = cfg.chunk_boost_books_factual if factual else cfg.chunk_boost_books_teaching
    return cfg.chunk_book_boost if re.match(books, header or "") else 0.0


def _rerank(query: str, chunks: List[RetrievedChunkV2], origin: str = "", factual: bool = False) -> List[RetrievedChunkV2]:
    """Score `chunks` against `query` with AtmicReRanker, add the book bonus, best first."""
    import reranker as reranker_mod
    if chunks:
        for c, s in zip(chunks, reranker_mod.score_pairs(query, [rerank_text(c) for c in chunks])):
            c.rerank_score, c.book_bonus = s, book_bonus(c.header, factual)
            c.origin = origin or c.origin
        chunks.sort(key=lambda c: c.score, reverse=True)
    return chunks


def rerank_text(c: RetrievedChunkV2) -> str:
    """What AtmicReRanker scores a chunk as: its header (book / narrator), the who's who names and gazetteer name
    variants it mentions, then the text. The model sees the text."""
    import expansion
    import glossary
    names = glossary.names_in(c.text)
    groups = expansion.groups_in(c.text)
    return "\n".join(filter(None, [
        c.header,
        f"Names: {', '.join(names)}" if names else "",
        f"Also called: {'; '.join(' = '.join(g) for g in groups)}" if groups else "",
        c.text,
    ]))


def _shingles(text: str, n: int = 3) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def near_duplicate(a: str, b: str, threshold: float = 0.6) -> bool:
    """Same passage, or the same account retold: 60% of the shorter text's word triples are in the longer one
    (a chunk of another, a story in two books, the same quote in two pools)."""
    sa, sb = _shingles(a), _shingles(b)
    return bool(sa and sb) and len(sa & sb) / min(len(sa), len(sb)) >= threshold


def _dedupe_candidates(chunks: List[RetrievedChunkV2]) -> List[RetrievedChunkV2]:
    """Drop exact/near-duplicate chunks (normalised first 200 chars); first occurrence wins."""
    seen: set[str] = set()
    deduped: List[RetrievedChunkV2] = []
    for c in chunks:
        key = " ".join(c.text.split()).lower()[:200]
        if key and key in seen:
            continue
        seen.add(key)
        deduped.append(c)
    return deduped


def _to_chunk(h, corpus: str = "") -> RetrievedChunkV2:
    return RetrievedChunkV2(
        chunk_id=h.uid, text=h.text, collection=h.collection_tag, source_file=h.source_file,
        step2_score=h.combined_score, corpus=corpus or h.corpus,
        query_passage_score=h.qp_sim, header=h.header, source_label=h.label,
    )


def final_k(turn: int) -> int:
    """Layer-2 passages in the prompt (the ledger aside): Phi-3 3 / 2 on a follow-up; Claude cfg.claude_chunks_*."""
    multi = turn >= 2
    if cfg.llm_provider == "claude":
        return cfg.claude_chunks_multi if multi else cfg.claude_chunks_single
    return 2 if multi else 3


def select_final(
    reranked: List[RetrievedChunkV2],
    bhagavan: Optional[RetrievedChunkV2],
    ledger_chunk: Optional[RetrievedChunkV2],
    turn: int,
    lead: int = 0,
    subs: Sequence[Sequence[RetrievedChunkV2]] = (),
) -> List[RetrievedChunkV2]:
    """Apply the single-/multi-turn mix table. `reranked` is sorted best-first.
    Phi-3 (trained on it): 3 passages on a first question, 2 + the ledger on a follow-up. Claude
    (llm_provider = claude): cfg.claude_chunks_single / cfg.claude_chunks_multi (4, 3 + the ledger).
    `subs` (a question asking several things): each request's passages, best first; each request's best passage
    comes right after the pins and the Bhagavan slot (the next best when another request already took it)."""
    multi = turn >= 2
    claude = cfg.llm_provider == "claude"
    k = final_k(turn)
    # `lead` pinned passages first (a named reference), then the Bhagavan-words slot, then by rerank. No passage
    # that repeats one already chosen (near_duplicate): the next best takes its place, so the model gets k distinct passages.
    final: List[RetrievedChunkV2] = []

    def add(c: Optional[RetrievedChunkV2]) -> bool:
        if c is None or any(c.chunk_id == x.chunk_id or near_duplicate(c.text, x.text) for x in final):
            return False
        final.append(c)
        return True
    for c in reranked[: min(lead, k - (bhagavan is not None))]:
        add(c)
    if bhagavan is not None:
        bhagavan.corpus, bhagavan.bhagavan_flag = "bhagavan", True
        add(bhagavan)
    for ranked in subs:
        if len(final) < k and ranked and all(ranked[0].chunk_id != x.chunk_id for x in final):
            next((c for c in ranked if add(c)), None)
    for c in reranked:
        if len(final) >= k:
            break
        if bhagavan is None or c.chunk_id != bhagavan.chunk_id:   # further pins first
            add(c)
    if multi and ledger_chunk is not None:
        ledger_chunk.multi_turn_flag = True
        final.append(ledger_chunk)
    for i, c in enumerate(final, start=1):
        c.rank = i
        # Phi-3 layout: every chunk of a follow-up is flagged (the ledger is rank 3, as the Retrievals CHECK
        # requires). Claude layout: the ledger comes after 3 passages, so only it is flagged.
        c.multi_turn_flag = multi and (not claude or c is ledger_chunk)
    return final


_HE = re.compile(r"\b(he|his|him)\b", re.I)


def resolve_he(question: str, history: Optional[List[Dict]]) -> str:
    """"When did his father die?" -> "When did Bhagavan's father die?" when neither the question nor the earlier
    questions name anyone: he / his / him is then Sri Ramana (reviewers' rule). Retrieval only."""
    import glossary
    prev = " ".join(h.get("question", "") for h in (history or [])[-cfg.ledger_max_turns:])
    if not _HE.search(question) or glossary.people_in(f"{prev}\n{question}"):
        return question
    return _HE.sub(lambda m: "Bhagavan's" if m[1].lower() == "his" else "Bhagavan", question)


def retrieval_query(query: str, history: Optional[List[Dict]], turn: int) -> str:
    """Previous questions (last ledger_max_turns) + the current one, oldest first: what a follow-up is ranked against
    ("When I keep asking this, I get a headache" after "Who am I?" is a question about Self-enquiry)."""
    if turn < 2 or not history:
        return query
    import smalltalk
    prev = [q for h in history[-cfg.ledger_max_turns:] if (q := h.get("question", "").strip()) and not smalltalk.kind(q)]
    # A topic switch that names nothing keeps the earlier topic: intended (ambiguous, and the conversation's thread wins).
    # Oldest words go first past 1000 chars: the reranker truncates only the passage, so the query must stay well under 512 tokens.
    return " ".join([*prev, query])[-1000:]


def gazetteer_keys(text: str) -> str:
    """`text` plus every gazetteer alias of the names it mentions: what the keyword filter reads."""
    import expansion
    extra = expansion.aliases(text)
    return f"{text}. {extra}" if extra else text


def keyword_query(query: str, history: Optional[List[Dict]], turn: int) -> str:
    """What sets the keyword base: the question itself when it names something specific; otherwise the latest earlier
    question that did, plus this one ("and his mother?" after a question about Kunju Swami stays with Kunju Swami)."""
    import keywords
    if turn < 2 or not history or keywords.has_specific(query):
        return query
    for h in reversed(history[-cfg.ledger_max_turns:]):
        q = h.get("question", "").strip()
        if q and keywords.has_specific(q):
            return f"{q} {query}"
    return query


_SUB = re.compile(r"\?\s+(?=\S)|;\s*|,?\s+and\s+(?=(?:what|who|whom|whose|which|when|where|why|how|in which|for which|"
                  r"from which|did|does|do|is|was|were)\b)", re.I)


def sub_requests(question: str) -> List[str]:
    """The separate requests of a question asking several things ("Who was Kanakammal, and what did she write?",
    "Who wrote Letters from Sri Ramanasramam, and in which language?"); [] for a single request. A later part
    naming nothing specific ("in which language") gets the first part in front, so it is searched for the same
    subject. Every part has 3+ words. At most cfg.chunk_sub_requests_max."""
    import keywords
    parts = [p.strip(" ,?") for p in _SUB.split(question) if p.strip(" ,?")]
    if len(parts) < 2 or min(len(p.split()) for p in parts) < 3:   # "When and where was he born?" is one request
        return []
    return [parts[0], *(p if keywords.has_specific(p) else f"{parts[0]} {p}" for p in parts[1:])][:cfg.chunk_sub_requests_max]


def retrieve_v2(
    query: str,
    dense_vec: List[float],
    turn: int,
    history: Optional[List[Dict]] = None,
) -> Tuple[List[RetrievedChunkV2], List[Any]]:
    """
    Primary retrieval entry point. Synchronous / CPU-bound — call via
    asyncio.to_thread. `dense_vec` is unused (kept for the pipeline's call
    signature). Returns (layer2_final_chunks, layer1_citations); citations
    carry display_flag / is_anchor / rerank_score.
    """
    import citation_retriever
    import chunk_retriever
    import expansion
    import keywords
    import ledger
    import postprocess
    import query_plan

    # Follow-ups: ranked against the conversation's questions, keyword base kept from the earlier topic when the
    # follow-up names nothing; "he" / "his" with nobody named is Bhagavan. Turn 1: the question itself.
    query = resolve_he(query, history)
    question = query   # this turn's own question (the factual test), before the conversation is prepended
    factual = postprocess.is_factual(question)
    kq = keyword_query(query, history, turn)
    query = retrieval_query(query, history, turn)

    # Claude Haiku reads the question before the keyword filter (query_plan.py): the keywords it names join the
    # filter's (the lexicon maps them to canonical keywords and aliases), and a question asking several different
    # things comes back as up to 3 requests, retrieved apart below. No plan: the lexicon match and the rule-based split.
    qp = query_plan.plan(question, history if turn >= 2 else None)   # follow-ups: Haiku reads the earlier questions and answers
    if qp and qp["query"] and turn >= 2:
        query = qp["query"]   # the follow-up, rewritten to stand alone: ranks instead of the concatenated earlier questions
    kq_filter = f"{kq} {', '.join(qp['keywords'])}" if qp and qp["keywords"] else kq   # pins stay on `kq`
    kq_filter = gazetteer_keys(kq_filter)   # step 0: the gazetteer's aliases join the keyword query

    citations = citation_retriever.retrieve_citations(query, kq_filter)

    biased, blind, bhagavan_hit = chunk_retriever.retrieve_chunks(query, kq_filter)
    candidates = _dedupe_candidates([_to_chunk(h) for h in biased + blind])

    _rerank(query, candidates, factual=factual)

    # Gazetteer-expanded query: the alias-expanded question is searched too, its best cfg.expanded_reserve new
    # candidates are compared by the cross-encoder against the expanded question and join the pool.
    if eq := expansion.alias_query(query):
        e_biased, e_blind, _ = chunk_retriever.retrieve_chunks(eq, kq_filter)
        have = {c.chunk_id for c in candidates}
        extra = [c for c in _dedupe_candidates([_to_chunk(h) for h in e_biased + e_blind]) if c.chunk_id not in have]
        candidates = sorted(candidates + _rerank(eq, extra[: cfg.expanded_reserve], "alias", factual), key=lambda c: c.score, reverse=True)

    # Mandatory Bhagavan-words slot (source authority: his own words first). It goes to the best reranked
    # passage of his own words: a bhagavan-flagged candidate, or the closest bhagavan-flagged chunk in the base.
    own = [c for c in candidates if chunk_retriever.is_bhagavan(c.chunk_id)]
    if bhagavan_hit is not None and all(c.chunk_id != bhagavan_hit.uid for c in own):
        hit_chunk = _to_chunk(bhagavan_hit, "bhagavan")
        own.append(_rerank(query, [hit_chunk], factual=factual)[0])
    bhagavan = max(own, key=lambda c: c.score) if own else None

    # An exact reference ("Talk 169", "verse 5 of Upadesa Saram") is a direct pull: its passages lead the
    # context, best reranked first; the Bhagavan-words slot follows them unless a pinned passage is his own words.
    lead = 0   # pinned passages at the head of `candidates`
    if cfg.keyword_first:
        pool = candidates + ([bhagavan] if bhagavan is not None and all(c.chunk_id != bhagavan.chunk_id for c in candidates) else [])
        mask = keywords.pin_mask(kq, [chunk_retriever.keywords_of(c.chunk_id) for c in pool])
        pinned = sorted((c for c, m in zip(pool, mask) if m), key=lambda c: c.score, reverse=True)
        if pinned:
            logger.info("retrieve_v2: %d passage(s) pinned for %s", len(pinned), sorted(keywords.reference_keys(kq)))
            ids = {c.chunk_id for c in pinned}
            candidates, lead = pinned + [c for c in candidates if c.chunk_id not in ids], len(pinned)
            if bhagavan is not None and any(c.chunk_id == bhagavan.chunk_id or chunk_retriever.is_bhagavan(c.chunk_id)
                                            for c in pinned):
                bhagavan = None   # a pinned passage of his own words already fills the slot

    # A question asking several things: each request is retrieved on its own (its own words and keywords, no
    # anchor) and reranked against itself; its best passage gets a place in the final set (select_final), so no
    # part of the question is crowded out by passages answering another part.
    subs: List[List[RetrievedChunkV2]] = []
    for sq in (qp["requests"] if qp is not None else sub_requests(question)):
        s_biased, s_blind, _ = chunk_retriever.retrieve_chunks(sq, gazetteer_keys(keyword_query(sq, history, turn)))
        subs.append(_rerank(sq, _dedupe_candidates([_to_chunk(h) for h in s_biased + s_blind]), "sub", factual))
    if subs:
        logger.info("retrieve_v2: %d requests in the question", len(subs))

    # Factual questions (who / when / where / which): the slot goes to his own words only when they rank at
    # least as well as the passage they would displace - a birth date lives in a biography. Every other question
    # keeps the mandatory slot.
    if bhagavan is not None and factual:
        rest = [c for c in candidates[lead:] if c.chunk_id != bhagavan.chunk_id]
        k = final_k(turn)
        displaced = rest[k - min(lead, k - 1) - 1] if len(rest) >= k - min(lead, k - 1) else None
        if displaced is not None and bhagavan.score < displaced.score:
            logger.info("retrieve_v2: factual question, Bhagavan slot yields (%.3f < %.3f)",
                        bhagavan.score, displaced.score)
            bhagavan = None

    # Book slot: one of the passages comes from the boosted books (above) when one is relevant enough - a bonus
    # alone cannot lift Talk 22 (0.5) past editorials scoring 0.9. It goes in at the head of the conversation part
    # (after pins), so the weakest passage drops.
    k_conv = final_k(turn) - (bhagavan is not None)
    rest = [c for c in candidates if bhagavan is None or c.chunk_id != bhagavan.chunk_id]
    if not any(c.book_bonus for c in rest[:max(k_conv, lead)] + [bhagavan] if c is not None):
        book = next((c for c in rest[lead:] if c.book_bonus and c.score >= cfg.chunk_book_slot_min), None)
        if book is not None:
            candidates.remove(book)
            candidates.insert(lead, book)

    ledger_chunk = None
    if turn >= 2:
        text = ledger.build_ledger_text(history, turn)
        if text:
            ledger_chunk = RetrievedChunkV2(
                chunk_id="ledger", text=text, collection="ledger",
                source_file="conversation_history", origin="ledger", is_ledger=True,
                corpus="ledger", rerank_score=0.0,
                display_text=ledger.build_ledger_text(history, turn, ellipsis=True),
            )

    final = select_final(candidates, bhagavan, ledger_chunk, turn, lead, subs)
    logger.info("retrieve_v2: %d L2 chunks (turn=%d, bhagavan=%s), %d L1 citations",
                len(final), turn, bhagavan is not None, len(citations))
    return final, citations
