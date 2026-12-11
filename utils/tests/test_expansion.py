from expansion import expand


def test_examples_from_requirements():
    assert "Self-realisation" in expand("What is Atma Jnana?")
    assert "Self-realisation" in expand("explain jnana")
    assert "who am i" in expand("What is Naan Yar").lower()
    assert "who am i" in expand("nan yar?").lower()
    assert {"Reality", "Forty", "Verses"} <= set(expand("Tell me about Ulladu Narpadu").split())


def test_reverse_and_noop():
    assert "Ulladu Narpadu" in expand("Reality in Forty Verses verse 3")
    assert expand("how do I sleep better") == "how do I sleep better"


def test_ashram_aliases_reach_corpus_spelling():
    for q in ("Where ramana maharishi ashramam located", "How to reach Ramana Ashram",
              "Ramana Maharshi Ashram timings", "stay at ramanashram"):
        words = expand(q).split()
        assert "Ramanasramam" in words, q
        assert words.count("Ramana") <= 1 and words.count("ramana") <= 1, q
    assert "Ramanasramam" not in expand("Ramana Maharshi teachings on silence")


def test_devotee_aliases():
    assert "Reddy" in expand("Who am I practiced by sri Balarama reddiar").split()
    assert "Kunjuswami" in expand("What did Kunju Swami say")
    assert "Poonja" in expand("Tell me about Papaji")
    # no single-word triggers that collide with common queries / other places
    assert expand("Meenakshi temple Madurai") == "Meenakshi temple Madurai"
    assert "Sarma" not in expand("Who am I?")


def test_spreadsheet_variations():   # original variation.xlsx via utils/scripts/import_gazetteer_xlsx.py
    assert "Alagammal" in expand("Who was Azhagammal?")
    assert "Ganapati" in expand("What did Nayana Muni write?")
    assert "Anjaneya" in expand("Hanuman story")
    assert "Akshara" in expand("Why was Aksharamanamalai written?")
    # generic / ambiguous variations stay out
    assert expand("Tell me about the peacock") == "Tell me about the peacock"
    assert "Tiruvannamalai" not in expand("What is Arunachala?")
    assert "Venkateswara" not in expand("Who was Venkataraman?")
    assert "Arthur" not in expand("Who was Lucia Osborne?")   # bare "Osborne" names her too
    assert "Ramanasramam" not in expand("What is the daily routine in an ashram?")


def test_aliases_lists_every_name_of_matched_groups_whole():
    import expansion
    a = expansion.aliases("What is Nan Yar?")
    assert "Who Am I" in a and "Self-Enquiry" in a
    assert expansion.aliases("What is peace?") == ""


def test_alias_query_spells_out_other_names_or_is_empty():
    import expansion
    q = expansion.alias_query("What is Nan Yar?")
    assert q.startswith("What is Nan Yar? (also called:") and "Who Am I" in q and len(q) <= 300
    assert expansion.alias_query("What is peace?") == ""
