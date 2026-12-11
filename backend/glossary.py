"""
Glossary — Ramana Maharshi teachings: Sanskrit, Tamil transliterations, and English terms.
Built from ramana_glossary.csv. English-only terms retained (593 unique entries).
Returns up to 3 matching term definitions for prompt injection.

Changes:
  N8:  lookup() now sorts matches by term length (descending) before
       truncating to max_terms. Longer terms are more specific matches —
       "self-enquiry" (12 chars) is more relevant than "self" (4 chars)
       when both appear in a query. Previously, matches were returned in
       dict insertion order (alphabetical), so "abhyasa" could displace
       "vichara" on a query about self-enquiry.
"""

import json
import os
import re
import unicodedata
from typing import Optional


# Glossary sourced from ramana_glossary.csv — English terms only.
# Source authority (docs/architecture.md): define a term from Bhagavan's own words first, then Muruganar and
# Arthur Osborne, then others; a definition from a general dictionary or from memory should be replaced.
_GLOSSARY: dict[str, str] = {
    'abhyasa': 'Spiritual practice, synonymous with sadhana, referring to the disciplined fixing of thoughts in the Self.',
    'abhyāsa': 'Spiritual practice, synonymous with sadhana, referring to the disciplined fixing of thoughts in the Self.',
    'abidance': "The practice of remaining established or fixed in one\\'s true nature as the Self. A state of steady awareness that doesn\\'t interfere with worldly duties.",
    'abidance in the self': "The state of remaining established in one\\'s true nature as pure consciousness, beyond personality and death.",
    'absolute': 'The ultimate Reality or Brahman - the non-dual consciousness that is the true nature of all existence and the Self.',
    'absolute being': "The ultimate Reality or Self that remains when all false identifications are removed. It is one\\'s true nature, beyond birth and death, which survives the destruction of the ego.",
    'absolute consciousness': 'The highest reality, consciousness without any attributes or limitations. It is existence itself, beyond all dualities and modifications.',
    'absorption': 'A state of deep meditative concentration where the sense of individual selfhood dissolves into pure consciousness. Complete immersion in the Self beyond all mental modifications.',
    'adi sankara': "The great 8th century Advaita Vedanta philosopher and teacher; founder of the non-dualistic school of Vedanta whose works influenced Sri Bhagavan\\'s teachings.",
    'advaita': 'Non-dualism, the philosophy that only one reality exists without a second.',
    'advaita vedanta': "The non-dual philosophy teaching the unity of individual self and ultimate Reality, which was Ramana\\'s eternal message.",
    'advaitins': 'Followers of Advaita Vedanta, the non-dualistic philosophy which teaches that there is only one Reality (Brahman) and all apparent multiplicity is illusory. They hold that the individual self and Brahman are one and the same.',
    'agamya': 'Future karma that would be created by present actions and bear fruit in future births. This type of karma ceases to be created once Self-realization occurs.',
    'ahankara': "The ego-sense or \\'I-maker\\' that creates false identification with the body-mind complex. The root cause of spiritual ignorance that must be transcended.",
    'ahimsa paramo dharma': 'Non-violence or harmlessness is the highest virtue, a fundamental principle in spiritual practice.',
    'ajata': 'The school of Advaita teaching that nothing is ever born or created, only the One Unity exists.',
    'ajnani': 'One who has not realized the Self and remains bound by thoughts and identification with the body-mind.',
    'ajñānī': 'One who has not realized the Self and remains bound by thoughts and identification with the body-mind.',
    'ajāta': 'The school of Advaita teaching that nothing is ever born or created, only the One Unity exists.',
    'akasa': 'Space; used as metaphor for consciousness which is always present but appears covered by thoughts and tendencies that must be removed.',
    'ananda': "Unsurpassable Bliss, the third aspect of the Self\\'s nature as sat-cit-ananda, representing the inherent joy of pure Being-Consciousness.",
    'anandan': "A Tamil name meaning \\'experiencer of bliss\\', referring to one who has tasted the joy of Self-realization or spiritual bliss.",
    'anma-viddai': 'Composed 24 April 1927 at request of Muruganar.',
    'annamalai swami': 'Construction overseer — Bhagavan personally supervised all ashram buildings through him; a jnana agni story',
    'anugraha': "Divine grace that can be received even in dream states and have profound, lasting effects on one\\'s spiritual life. It represents the power of the divine that transcends ordinary distinctions between dream and waking experience.",
    'appala pattu': 'Composed when mother Azhagammal came to live with him at Virupaksha Cave. Uses making of appalam (papad) as spiritual metaphor.',
    'appalam song': 'Composed when mother Azhagammal came to live with him at Virupaksha Cave. Uses making of appalam (papad) as spiritual metaphor.',
    'arathi': 'The ceremonial waving of lights before a deity or sacred shrine. A devotional practice expressing reverence and creating spiritual atmosphere.',
    'arati': 'The ceremonial waving of lights before a deity or sacred shrine. A devotional practice expressing reverence and creating spiritual atmosphere.',
    'arthur osborne': 'British editor-devotee — founder of The Mountain Path journal; wrote Ramana Maharshi and the Path of Self-Knowledge',
    'arunacalesvara': 'The presiding deity of Tiruvannamalai temple, a form of Lord Shiva. Ramana regarded Arunachala hill and its deity as his guru and the embodiment of the Self.',
    'arunachala': "The sacred hill at Tiruvannamalai where Ramana lived, considered by him as the physical form of Shiva and his guru. Ramana called it \\'the Immovable\\' and saw it as drawing devotees to itself for spiritual realization.",
    'arunachala ashtakam': 'A hymn of eight verses composed by Ramana in praise of the sacred mountain Arunachala, expressing deep devotion and surrender to the mountain as the Self.',
    'aruṇācala': "The sacred hill at Tiruvannamalai where Ramana lived, considered by him as the physical form of Shiva and his guru. Ramana called it \\'the Immovable\\' and saw it as drawing devotees to itself for spiritual realization.",
    'aruṇācala aṣṭakam': 'A hymn of eight verses composed by Ramana in praise of the sacred mountain Arunachala, expressing deep devotion and surrender to the mountain as the Self.',
    'arya vritta': 'A complex Sanskrit poetic meter considered one of the most difficult in classical Sanskrit prosody. Sri Bhagavan composed verses in this meter effortlessly.',
    'asana': 'Steady, comfortable posture for meditation or spiritual practice, which naturally results from deep, continuous Self-enquiry.',
    'ashram': 'A spiritual hermitage or monastery where seekers live and practice under the guidance of a realized master. Refers specifically to Sri Ramanasramam where Ramana lived.',
    'ashtanga yoga': 'The eight-limbed path of yoga as codified by Patanjali. A systematic approach to spiritual practice that Ramana accepted as a valid path alongside Self-enquiry.',
    'ashtavakra gita': 'A classical Advaitic text teaching that Brahman is not separate from oneself and can be realized here and now. It emphasizes the immediate availability of Self-realization.',
    'ashtavakra-gita': 'A classical Advaitic text teaching that Brahman is not separate from oneself and can be realized here and now. It emphasizes the immediate availability of Self-realization.',
    'aspirants': 'Spiritual seekers who are earnestly pursuing self-realization through various practices including self-enquiry.',
    'asrama': 'The spiritual community or hermitage, referring to Sri Ramanasramam where devotees gathered around Ramana.',
    'asramam': 'A hermitage or spiritual center where seekers gather around a sage for spiritual guidance. Refers specifically to Sri Ramanasramam at the foot of Arunachala where Ramana lived and taught.',
    'astral body': 'Subtle body that can travel beyond physical limitations, mentioned in the context of spiritual experiences and visions of the Guru.',
    'atma': "The true Self or pure consciousness, identical with Brahman, which is one\\'s essential nature.",
    'atma bodha': 'Translated by Sri Ramana Maharshi from Sanskrit to Tamil. Original work by Sri Adi Shankaracharya.',
    'atma bodham': 'Translated by Sri Ramana Maharshi from Sanskrit to Tamil. Original work by Sri Adi Shankaracharya.',
    'atma sakshatkara': 'Translated by Sri Ramana Maharshi from Sanskrit to Tamil. Original work from Agamas.',
    'atma vichara': "Self-enquiry, the primary method of spiritual practice taught by Sri Ramana. It involves the persistent questioning \\'Who am I?\\' to discover one\\'s true nature beyond the ego-mind.",
    'atma-vidya': 'Knowledge of the Self or Atman, the supreme spiritual knowledge that leads to Self-realization.',
    'atman': "The individual Self which is ultimately identical with Brahman, the universal Self. It is one\\'s true nature, pure consciousness, beyond all attributes and limitations.",
    'ātma vicāra': "Self-enquiry, the primary method of spiritual practice taught by Sri Ramana. It involves the persistent questioning \\'Who am I?\\' to discover one\\'s true nature beyond the ego-mind.",
    'ātma-vidyā': 'Knowledge of the Self or Atman, the supreme spiritual knowledge that leads to Self-realization.',
    'ātman': "The individual Self which is ultimately identical with Brahman, the universal Self. It is one\\'s true nature, pure consciousness, beyond all attributes and limitations.",
    'ātmā': "The Self or individual soul, which in Ramana\\'s non-dual teaching is identical with the universal Self or Brahman. The realized being knows himself as Atma alone.",
    'who am i': 'The fundamental inquiry taught by Ramana to trace the ego back to its source in the Self. Not mere intellectual analysis but a method to focus the mind at its source.',
    'who am i?': "Bhagavan's replies to Sivaprakasam Pillai's questions in 1902, later amplified and arranged in book form as Who Am I? (Nan Yar?), perhaps the most widely appreciated prose exposition by Sri Bhagavan; it exists as questions and answers and as an essay.",
    'witness': 'One who embodies and demonstrates spiritual truth through their very being. In Advaita, also refers to the witnessing consciousness that observes all mental modifications without being affected.',
    'yoga': 'Union or spiritual practice, but Ramana emphasizes that true yoga consists in finding out who seeks reunion rather than focusing on the practice itself.',
    'yoga nidra': 'A deep sleep-like state or Self-hypnotism that can arise during spiritual practice. Ramana distinguished this from true Self-realization as it represents a divergent path from salvation.',
    'yogis': 'Practitioners of yoga who have achieved union with the divine or Self through various spiritual practices and disciplines.',
    'yogīs': 'Practitioners of yoga who have achieved union with the divine or Self through various spiritual practices and disciplines.',
    'āgāmya': 'Future karma that would be created by present actions and bear fruit in future births. This type of karma ceases to be created once Self-realization occurs.',
    'ākāśa': 'Space; used as metaphor for consciousness which is always present but appears covered by thoughts and tendencies that must be removed.',
    'āsana': 'Steady, comfortable posture for meditation or spiritual practice, which naturally results from deep, continuous Self-enquiry.',
    'āśrama': 'A hermitage or spiritual center where seekers gather around a sage for spiritual guidance. Refers specifically to Sri Ramanasramam at the foot of Arunachala where Ramana lived and taught.',
    'īśvara': 'The personal God or Supreme Lord who governs the universe. In Advaita, Isvara is the Self viewed from the perspective of the phenomenal world, ultimately identical with Brahman.',
    'śaiva': "The 63 Tamil saints devoted to Lord Shiva whose lives are recorded in the Periyapuranam. Their example of renunciation and devotion inspired Ramana\\'s spiritual awakening.",
    'śakti': 'The divine power or energy; consciousness in its dynamic aspect, ultimately identical with the Self.',
    'śaṅkarācārya': 'The great Advaita Vedanta teacher Adi Shankara, often referenced in discussions of non-dual philosophy.',
    'śiva': 'The eternal divine reality, representing the absolute consciousness that is beyond all appearances and visions.',
    'śraddhā': 'Faith or earnestness of purpose that is essential for spiritual knowledge and progress.',
    'śravaṇa': 'Hearing or listening to spiritual teachings; one of the traditional stages mentioned in scriptures.',
    'śrī bhagavān': "Honorific title for Sri Ramana Maharshi meaning \\'the revered Blessed One\\'. The prefix \\'Sri\\' adds respect and veneration to acknowledge his spiritual greatness.",
    'śāstras': "Scriptures or authoritative texts; Ramana emphasizes that Self-knowledge doesn\\'t require scriptural study but direct experience.",
    'vāsanā': 'Mental tendencies or impressions that expand into the triad of experiencer, experience, and experienced world.',
    'vāsanās': 'Subtle mental tendencies or impressions from past actions and experiences that create attachments and drive future thoughts and actions. They are destroyed through sustained meditation and Self-enquiry.',
    'waking': 'One of the three states of consciousness along with dream and sleep; considered by Ramana to be no different from dream.',
    'yama': 'Ethical restraints or moral disciplines that form the foundation of spiritual practice, including non-violence, truthfulness, and other moral principles.',
    'vivekachudamani': 'The Crest-Jewel of Discrimination; a classical Advaita Vedanta text by Adi Shankara that Sri Bhagavan translated into Tamil prose.',
    'vivekachudamani avataraika': "Introduction to Ramana\\'s Tamil prose translation of Adi Sankara\\'s Vivekachudamani.",
    'vivekacudamani': 'A classical Advaita Vedanta text by Adi Shankara which Ramana translated into Tamil prose, dealing with discrimination between the Real and unreal.',
    'vivekacūḍāmaṇi': 'A classical Advaita Vedanta text by Adi Shankara which Ramana translated into Tamil prose, dealing with discrimination between the Real and unreal.',
    'viswatma darshan': 'Vision of the universal self, equivalent to cosmic vision but focused on the Self aspect rather than form.',
    'viswarupa darshan': 'Vision of the cosmic form, a spiritual experience of seeing the universal aspect of divinity.',
    'viswanatha swami': "Viswanathan (Viswanatha Brahmachari), a younger relative of Sri Bhagavan, who came to the Ashram in 1923 at nineteen, without telling anyone at home, and remained.",
    'virupaksha cave': 'A cave on Arunachala hill where Sri Ramana Maharshi lived and gave teachings for many years.',
    'virupaksa': 'Cave on Arunachala hill where Ramana lived before moving to Skandasramam. It was one of his early residences during his years on the mountain.',
    'viparita bhavana': 'Wrong notion or false idea about the Self, where one identifies with the body-mind complex instead of pure consciousness. This false identification is what needs to be removed for Self-realization.',
    'viparīta bhāvanā': 'Wrong notion or false idea about the Self, where one identifies with the body-mind complex instead of pure consciousness. This false identification is what needs to be removed for Self-realization.',
    'viśvarūpa darśan': 'Vision of the cosmic form, a spiritual experience of seeing the universal aspect of divinity.',
    'viśvātmā darśan': 'Vision of the universal self, equivalent to cosmic vision but focused on the Self aspect rather than form.',
    'self-enquiry': "The core practice taught by Ramana — tracing the \\'I\\' thought back to its source by persistently asking \\'Who am I?\\'",
    'self-inquiry': "American spelling variant of self-enquiry. The practice of tracing the \\'I\\' thought back to its source.",
    'self-realization': "The direct recognition of one\\'s true nature as pure consciousness, identical with Brahman.",
    'self-surrender': "Complete surrender of the ego-will to the divine or the Guru, which Ramana taught as an alternative path to self-enquiry.",
    'sat-chit-ananda': "The three-fold nature of the Self: Existence (Sat), Consciousness (Chit), and Bliss (Ananda).",
    'satchidananda': "Another spelling of Sat-Chit-Ananda: the three-fold nature of the Self as Being-Consciousness-Bliss.",
    'vasana': 'Mental tendencies or impressions from past actions and experiences that create attachments and drive future thoughts.',
    'vasanas': 'Plural of vasana. The accumulated mental tendencies and impressions that bind the individual to the cycle of birth and death.',
    'vichara': "Self-enquiry; the method of questioning \\'Who am I?\\' to discover the source of the ego and realize the Self.",
    'guru': "The spiritual teacher or guide. Ramana taught that the inner Guru — the Self — is the ultimate teacher.",
    'jnana': "Knowledge of the Self; the highest form of knowledge that leads directly to liberation.",
    'moksha': "Liberation from the cycle of birth and death; the ultimate goal of spiritual practice in Hindu traditions.",
    'bhakti': "Devotion to God or the Guru. Ramana accepted bhakti as a valid path that ultimately leads to Self-knowledge.",
    'karma': "Action and its consequences. Ramana distinguished between prarabdha (past) karma and agamya (new) karma.",
    'maya': "Illusion or the power that makes the unreal appear real. The force that creates the appearance of individual existence separate from Brahman.",
    'brahman': "The ultimate reality; pure consciousness without attributes. In Advaita Vedanta, identical with the individual Self (Atman).",
    'advaita': 'Non-dualism, the philosophy that only one reality exists without a second.',
    'ego': "The false identification with the body-mind complex; the \\'I\\' thought that must be traced back to its source in the Self.",
    'mind': "The faculty of thought; Ramana taught that the mind must be turned inward through self-enquiry to discover its source in the Self.",
    'meditation': "Focusing the mind on the Self or on a chosen object of contemplation. Ramana recommended self-enquiry as the highest form of meditation.",
    'silence': "The natural state of the Self; Ramana often taught through silence, which he called the highest form of teaching.",
    'grace': "Divine grace (anugraha); Ramana taught that the Guru\\'s grace is essential for Self-realization.",
    'liberation': "Freedom from the cycle of birth and death; the recognition of one\\'s true nature as the Self.",
    'consciousness': "Pure awareness; the fundamental nature of the Self. In Advaita, consciousness is not a property of the mind but the very ground of existence.",
    'awareness': "Pure knowing without an object; the natural state of the Self when the mind is still.",
    'being': "Pure existence; Sat. One of the three aspects of the Self in Sat-Chit-Ananda.",
    'bliss': "Ananda; the inherent joy of pure Being-Consciousness. Not a feeling but the natural state of the Self.",
    'peace': "The natural state of the Self; the stillness that remains when the mind ceases its activity.",
    'surrender': "Prapatti; complete surrender to the divine will or the Guru. Ramana taught this as equivalent to self-enquiry in its effect.",
    'enquiry': "Self-enquiry (atma vichara); the practice of tracing the \\'I\\' thought to its source by asking \\'Who am I?\\'",
    'realization': "Self-realization; the direct recognition of one\\'s true nature as pure consciousness.",
    'prarabdha': "The portion of past karma that has begun to bear fruit in the current life. It continues even after Self-realization.",
    'samskaras': "Deep mental impressions from past actions and experiences that shape one\\'s tendencies and reactions.",
    'turiya': "The fourth state of consciousness beyond waking, dream, and deep sleep; the witness of the three states.",
    'sphurana': "A subtle luminous vibration in the Heart; the first subtle sign of the I-I, the pure I-consciousness.",
    'hridayam': "The spiritual Heart; the centre of pure consciousness in the right side of the chest where Ramana said the Self resides.",
    'jivatman': "The individual self bound by ego-identification; in Advaita, ultimately identical with Paramatman.",
    'paramatman': "The universal Self or supreme Soul; in Advaita identical with Brahman and the individual Atman.",
}


# Terms from the owner-supplied glossary_definition.docx (override older entries of the same key).
# Skipped: 'sat' and 'the thought' (defined in the docx, but whole-word matching would fire on ordinary English).
_NEW_TERMS: dict[str, str] = {
    'ajnana': "Ignorance or lack of knowledge regarding one's own true nature as the Self.",
    'ananda': 'Bliss, beatitude, or spiritual joy inherent in the Self.',
    'anugraham': 'Grace or divine blessing.',
    'ashram': 'The establishment or community that grows around a Sage or Guru.',
    'asramam': "The Tamil form of 'Ashram'.",
    'asuric': 'Diabolical, evil, or demoniac in nature.',
    'atmaswarupa': 'The form/nature of the Spirit or Self; used to indicate that the universe exists only as a manifestation of the Spirit.',
    'avatar': 'An incarnation or divine descent of God (or an aspect of God, such as Vishnu or Siva) into a physical form for a specific divine purpose.',
    'ayurveda': 'The traditional Hindu system of medicine.',
    'bhagavan': 'Literally "the Blessed One" or "God"; a title used by common consent for supreme Sages who are recognized as being completely one with the Absolute.',
    'bhakta': 'A devotee; one who approaches God or the Guru through love and devotion.',
    'bhakti-marga': 'The spiritual path of love and devotion to God or the Guru.',
    'bhakti': 'Divine love or devotion.',
    'bheda': 'Otherness or difference; the dualistic view that regards oneself as separate/other than God (contrasted with Abheda or non-duality).',
    'bhiksha': 'An offering of food given to a Guru or ascetic; in Sri Ramanasramam, providing a meal shared equally by all.',
    'brahma': 'The Personal God conceived in His aspect as the Creator (one of the Hindu Trinity alongside Vishnu and Siva).',
    'brahman': 'The Absolute, highest, non-dual Reality; the ultimate unconditioned substratum of all existence.',
    'brahmin': 'A member of the highest of the four traditional Hindu castes, historically dedicated to spiritual study, teaching, and priesthood.',
    'chakra': 'A subtle energy center or wheel along the spine in yogic and tantric paths through which kundalini ascends.',
    'chela': 'A disciple or pupil of a Guru.',
    'chit': 'Pure Consciousness or absolute intelligence.',
    'daivic': 'God-like, holy, or divine.',
    'darshan': 'Literally "sight"; enjoying the grace of a Sage\'s presence or beholding a holy image.',
    'dharma': "Righteousness, cosmic harmony, virtuous duty, or a person's natural role in life.",
    'dhoti': 'A white cotton cloth wrapped around the waist and worn by men in South India.',
    'diksha': 'Formal spiritual initiation bestowed by a Guru.',
    'giripradakshina': "Circumambulating the sacred Hill Arunachala with one's right side facing the hill.",
    'guru': 'A spiritual Master or Teacher; in its highest sense (Sadguru), one who has realized Oneness with the Spirit and leads disciples to Self-realization.',
    'jnana': 'Direct spiritual Knowledge, Divine Wisdom, or Enlightenment.',
    'jnana-marga': 'The Path of Knowledge or spiritual understanding based on direct inner inquiry.',
    'jnani': 'A Sage of Wisdom; one who has attained complete Enlightenment and abides permanently in non-dual Absolute Knowledge (Mukta).',
    'iswara': 'The Personal God or Supreme Lord presiding over creation, preservation, and dissolution.',
    'ishwara': 'The Personal God or Supreme Lord presiding over creation, preservation, and dissolution.',
    'easwara': 'The Personal God or Supreme Lord presiding over creation, preservation, and dissolution.',
    'japa': 'Repetition or incantation of a sacred word, mantra, or divine name.',
    'jayanthi': 'The birth anniversary celebration of a Deity, Sage, or Guru.',
    'kali yuga': 'The Dark or Iron Age of spiritual decline, the last of the four yugas, which began in 3102 B.C. following the Mahabharata War.',
    'karma': 'Action or deeds; also the universal law of cause and effect governing destiny based on past actions.',
    'prarabdha': 'That portion of accumulated past karma destined to be worked out in the current lifespan.',
    'sanchita': 'The accumulated reserve of past karma held over from previous births.',
    'agami': 'The new karma accumulated through present actions that will yield fruit in future births.',
    'agamya': 'The new karma accumulated through present actions that will yield fruit in future births.',
    'kavyakanta': 'An honorific title meaning "one whose speech is like poetry"; given to Kavyakantha Ganapati Muni for his extraordinary facility in composing spontaneous Sanskrit verse.',
    'krishna': 'The eighth Avatar of Vishnu; the divine teacher whose instructions form the Bhagavad Gita.',
    'kumbhabhishekam': 'The formal consecration or re-consecration ceremony of a temple or shrine.',
    'lingam': 'An upright column of stone representing Lord Siva or the unmanifest Absolute in which all beings are absorbed.',
    'maharshi': 'Literally Maha-Rishi ("Great Sage"); a title given to a Seer who opens or reveals a direct spiritual path to Realization.',
    'mantapam': 'A open stone hall or shrine supported by pillars.',
    'mantra': 'A sacred formula or cosmic sound form used for meditation, incantation, or prayer.',
    'marga': 'A path or mode of spiritual approach (primarily Jnana-marga, Bhakti-marga, and Karma-marga).',
    'aham-vritti': 'The primary mental mode or "I-thought" from which all secondary thoughts (sankalpas) arise; tracing its origin back to the Heart is the central mechanism of Self-enquiry.',
    'math': 'A monastic establishment, private shrine, or meeting place for ascetics.',
    'mutt': 'A monastic establishment, private shrine, or meeting place for ascetics.',
    'matrubhuteswara': "God (Iswara) in the form of the Mother; also refers to the temple shrine erected over the samadhi of Bhagavan's mother, Alagammal.",
    'maulvi': 'A Muslim scholar learned in Islamic doctrine and law; the Islamic equivalent of a pandit.',
    'moksha': 'Complete liberation or salvation from ignorance, duality, and the cycle of births and deaths.',
    'mouna': 'Silence; the state of thought-free pure Being, which Sri Bhagavan declared to be the highest and most potent spiritual instruction.',
    'mauna': 'Silence; the state of thought-free pure Being, which Sri Bhagavan declared to be the highest and most potent spiritual instruction.',
    'mouni': 'An ascetic who has taken a vow of silence.',
    'mount meru': "The mythological golden mountain at the centre of the universe. In the Arunachala Mahatmyam, Lord Siva says that neither Kailasa nor Meru is comparable to Arunachala: they are only His abodes, whereas the Hill is Siva Himself.",
    'mukta': 'One who has attained Moksha or complete liberation.',
    'mukti': 'Deliverance or liberation; synonymous with Moksha.',
    'muni': 'A Sage or silent Seer.',
    'nataraja': 'Lord Siva depicted in the cosmic dance of creation, preservation, and dissolution of the universe.',
    'nirvikalpa samadhi': 'A state of Self-absorption or trance wherein mental activity and sensory awareness of the body/world are temporarily suspended.',
    'nishkamyakarma': 'Action performed selflessly without attachment to its fruits or egoic doership.',
    'pandit': 'A scholar learned in Hindu scriptures, doctrines, and philosophy.',
    'paramatman': 'The Supreme Spirit or Self; non-different from Atman.',
    'parayanam': 'Chanting or singing of sacred scriptural texts.',
    'pial': 'A raised stone or concrete platform built outside the porch or entrance of a South Indian house.',
    'pradakshina': "Circumambulating a sacred hill, temple, or person keeping the object to one's right.",
    'prana': 'The vital breath or life-force animating the physical body.',
    'pranayama': 'Breath regulation or retention used to steady the mind.',
    'prarabdhakarma': 'That portion of accumulated past karma destined to be worked out in the current lifespan.',
    'prasadam': 'Sacred offerings (such as food, flowers, or ashes) given to or blessed by the Guru/deity and distributed to devotees as a vehicle of Grace.',
    'prasad': 'Sacred offerings (such as food, flowers, or ashes) given to or blessed by the Guru/deity and distributed to devotees as a vehicle of Grace.',
    'puja': 'Ritualistic or ceremonial worship performed with flowers, water, and incantations.',
    'pujari': 'A priest who performs puja.',
    'purana': 'Ancient scriptural texts containing mythological stories, allegories, and symbolic spiritual lore.',
    'purusha': 'The Supreme Spirit or Conscious Soul, contrasted with primordial Matter (Prakriti).',
    'rishi': 'A Sage or spiritual Seer who perceives eternal truths.',
    'rudra': 'Lord Siva in His aspect as the fierce or Proclaiming Deity who destroys limitations.',
    'rupa': 'Form or shape.',
    'sadhaka': 'A spiritual aspirant actively pursuing a path of practice.',
    'sadhana': 'Spiritual effort, technique, or discipline undertaken to achieve liberation.',
    'sadhu': 'An ascetic who has renounced worldly home and possessions in pursuit of Truth.',
    'sahaja samadhi': 'The natural, effortless, and permanent state of non-dual abidance in the Self, maintained continuously during active daily life without requiring trance.',
    'saivite': 'A worshipper or follower of Lord Siva, typically associated with non-dual philosophy (Advaita).',
    'sakti': 'The dynamic manifesting power, force, or energy of the Divine.',
    'shakti': 'The dynamic manifesting power, force, or energy of the Divine.',
    'samadhi': "Absorption of the mind in the Self/Spirit (or euphemistically used to refer to a Saint's physical tomb or passing).",
    'samatva': 'Equanimity; treating all beings and circumstances equally by perceiving the underlying Spirit in all.',
    'sambhu': 'A name of Lord Siva signifying Him as the Bounteous or Auspicious One.',
    'samsara': 'The continuous cycle of births, deaths, and worldly attachments.',
    'sankalpas': 'Latent desires, mental resolutions, or volition giving rise to thought-waves.',
    'sanyasin': 'A renunciate or monk belonging to the fourth stage of life (Sannyasa).',
    'sannyasin': 'A renunciate or monk belonging to the fourth stage of life (Sannyasa).',
    'sari': 'The traditional long wrapped garment of silk or cotton worn by women in India.',
    'sarvardhikari': 'The chief manager or administrative head in charge of an institution or Ashram.',
    'sarvadhikari': 'The chief manager or administrative head in charge of an institution or Ashram.',
    'sastraic': 'According to or based upon the sacred scriptural rules (Sastras).',
    'sadguru': 'A fully realized Master who embodies divine power and leads seekers to the inner Self.',
    'sattvic': 'Pure, harmonious, and spiritual in quality (derived from sattva, one of the three fundamental qualities or gunas).',
    'sattya-yuga': 'The golden age of truth and purity in the cosmic cycle.',
    'satya yuga': 'Also Krita Yuga; the Golden Age of truth and spiritual purity, the first of the four yugas.',
    'shahada': 'The fundamental Islamic declaration of faith (La ilaha ill\' Allah, "There is no god but God").',
    'siddha': 'A perfected being; or an ascetic who has attained supernatural powers.',
    'siddhi': 'Supernatural or occult powers (thaumaturgic powers); also denotes ultimate spiritual attainment.',
    'siva': 'The Supreme Lord; in non-dual philosophy, the Absolute personified as the destroyer of the ego and all limitations.',
    'sivaswarupa': 'Having the form/nature of Siva.',
    'sri': 'An honorific prefix meaning blessed, beatific, or sacred.',
    'sruti': 'Revealed scripture (specifically the Vedas and Upanishads) heard directly by ancient Seers.',
    'swami': 'Literally "Lord"; a respectful title given to a spiritual teacher or monk.',
    'swarupa': "One's inherent, true, and essential nature as the Self.",
    'taluq': 'A local governmental administrative district.',
    'tao': 'In Chinese philosophy, used both for the spiritual path (sadhana) and the ultimate Goal/Absolute.',
    'tapas': 'Spiritual penance, austerity, or intense inner burning that purifies the mind.',
    'tirtha': 'A sacred bathing tank, holy river, or place of pilgrimage.',
    'upadesa': 'Direct spiritual instruction or guidance imparted by a Guru to a disciple.',
    'vairagya': 'Dispassion, detachment, or freedom from worldly desires.',
    'vasanas': 'Latent mental impressions, propensities, or subtle tendencies inherited from past lives that drive thoughts and actions.',
    'vedas': 'The oldest revealed sacred scriptures of Hinduism.',
    'vichara': 'Self-enquiry; the practice of discriminative investigation into the source of the "I-thought".',
    'vijnana': 'Specialized or direct intuitive knowledge of the Self transcending intellectual concepts.',
    'vishnu': 'God in His aspect as the Preserver and Sustainer of the universe.',
    'yoga': 'Literally "Union"; spiritual practices designed to quiet the mind and unite the individual self with the Supreme.',
    'yogi': 'A practitioner or adept who has mastered the path of Yoga.',
    'yuga': 'An epoch or cosmic age. The four recurring ages in the cosmic cycle (Manvantara) are Satya (Krita), Treta, Dwapara, and Kali Yuga.',
    'three kinds of karma': 'Prarabdha: the portion of past karma allotted to be worked out in the present lifetime/body. Sanchita: the accumulated reserve of past karma held over from previous births. Agami (Agamya): the new karma accumulated through present actions that will yield fruit in future births.',
    # Calendar, astrological and time terms
    'nakshatra': 'A lunar asterism or star constellation through which the Moon passes in its monthly orbit (27 in total).',
    'tithi': 'A lunar day; one-thirtieth of a lunar month, based on the changing angular distance between the Sun and the Moon.',
    'panchanga': 'The traditional Hindu astrological almanac that calculates five astronomical parameters: tithi, vara (weekday), nakshatra, yoga, and karana.',
    'panchangam': 'The traditional Hindu astrological almanac that calculates five astronomical parameters: tithi, vara (weekday), nakshatra, yoga, and karana.',
    'paksha': 'A lunar fortnight of 15 lunar days: Sukla Paksha (bright, waxing) or Krishna Paksha (dark, waning).',
    'sukla paksha': 'The bright or waxing lunar fortnight leading up to the Full Moon (Pournami).',
    'sita paksha': 'The bright or waxing lunar fortnight leading up to the Full Moon (Pournami).',
    'krishna paksha': 'The dark or waning lunar fortnight leading up to the New Moon (Amavasya).',
    'lagna': 'The ascendant: the zodiacal sign rising on the eastern horizon at a given time and place (e.g. birth time).',
    'ghadi': 'A traditional Indian unit of time equal to 24 minutes (60 ghadis make one 24-hour day).',
    'ghadis': 'A traditional Indian unit of time equal to 24 minutes (60 ghadis make one 24-hour day).',
    'ghati': 'A traditional Indian unit of time equal to 24 minutes (60 ghadis make one 24-hour day).',
    'ghatis': 'A traditional Indian unit of time equal to 24 minutes (60 ghadis make one 24-hour day).',
    'sankranti': "The solar transit when the Sun enters a new zodiac sign (Rasi), e.g. Mesha Sankramana denotes the Sun's transit into Aries.",
    'sankramanam': "The solar transit when the Sun enters a new zodiac sign (Rasi), e.g. Mesha Sankramana denotes the Sun's transit into Aries.",
    'janma-nakshatra': 'The birth star: the lunar asterism under which an individual is born.',
    'rasi': 'An astrological sign of the zodiac (12 in total, such as Mithuna [Gemini], Tula [Libra], or Mesha [Aries]).',
    'ayanamsa': 'The precession of the equinoxes, used in sidereal astrological calculations.',
    'grahana': 'An eclipse: Surya Grahana (solar eclipse) or Chandra Grahana (lunar eclipse).',
    'graha': 'A celestial planet or influencer in traditional Indian astronomy and astrology.',
    'ardra': "The 6th lunar asterism (in Orion/Gemini), literally 'wet' or 'overflowing with compassion'. Ardra Darshan commemorates Lord Siva's cosmic dance (Ananda Tandava); Sri Bhagavan was born on the night of Ardra Darshan.",
    'arudra': "The 6th lunar asterism (in Orion/Gemini), literally 'wet' or 'overflowing with compassion'. Ardra Darshan commemorates Lord Siva's cosmic dance (Ananda Tandava); Sri Bhagavan was born on the night of Ardra Darshan.",
    'ardra darshan': "The 6th lunar asterism (in Orion/Gemini), literally 'wet' or 'overflowing with compassion'. Ardra Darshan commemorates Lord Siva's cosmic dance (Ananda Tandava); Sri Bhagavan was born on the night of Ardra Darshan.",
    'punarvasu': 'The 7th lunar asterism (in Gemini); the birth star (Janma-Nakshatra) of Sri Ramana Maharshi.',
    'krittika': 'The 3rd lunar asterism (Pleiades), associated with Lord Skanda/Murugan; celebrated annually in the Karthigai Deepam festival when the sacred beacon is lit atop Arunachala.',
    'kartikai': 'The 3rd lunar asterism (Pleiades), associated with Lord Skanda/Murugan; celebrated annually in the Karthigai Deepam festival when the sacred beacon is lit atop Arunachala.',
    'visakha': 'The 16th lunar asterism; recorded as the star under which the sacred cow Lakshmi attained liberation (Mukti).',
    'mrigasira': 'The 5th lunar asterism; the star/month during which the ancient Linga of Arunachala took shape as a column of light.',
    'moola': 'The 19th lunar asterism; associated with the Puranic event where Lord Siva transformed jackals into horses for Saint Manikkavachakar.',
    'kala': "Time itself, a division of time, or the 'ripening' of time when spiritual knowledge takes firm root in the seeker's mind.",
    'krita yuga': 'Another name for Satya Yuga, the Golden Age of truth and spiritual purity.',
    'treta yuga': 'The second of the four yugas (cosmic ages).',
    'dwapara yuga': 'The third of the four yugas (cosmic ages).',
    'muhurta': 'A measure of time equal to 48 minutes; or an astrologically auspicious window for spiritual practices or ceremonies (e.g. Brahmi Muhurtham, the early morning hours before dawn).',
    'muhurtham': 'A measure of time equal to 48 minutes; or an astrologically auspicious window for spiritual practices or ceremonies (e.g. Brahmi Muhurtham, the early morning hours before dawn).',
    'avastha': 'A state or condition of experience; the three alternating states are Jagrat (waking), Swapna (dream), and Sushupti (deep dreamless sleep).',
    'jagrat': 'The waking state, one of the three avasthas.',
    'swapna': 'The dream state, one of the three avasthas.',
    'sushupti': 'Deep dreamless sleep, one of the three avasthas.',
    'mahanirvana': 'The final dissolution or passing away of a liberated Sage from the physical body.',
    'mahasamadhi': 'The final dissolution or passing away of a liberated Sage from the physical body.',
}
_GLOSSARY.update(_NEW_TERMS)

# Context of each composition: who composed it, whom it addresses or who asked for it, and the
# occasion (compositions_glossary.docx). Keys are the composition's names; names that are also
# teaching terms ('who am i', 'self-enquiry', 'spiritual instruction') keep their teaching entry.
_COMPOSITIONS: dict[tuple[str, ...], str] = {
    ("arunachala akshara mana malai", "akshara mana malai", "aksharamanamalai", "marital garland of letters"):
        "Composed by Bhagavan at Virupaksha Cave around 1914 and addressed to Arunachala as the Divine Bridegroom: 108 Tamil couplets in alphabetical order, sung while walking around the hill, after his sadhu-devotees asked for a song by which householders would recognise them when they went for alms. The soul (jiva) is the bride longing for union with Lord Arunachala.",
    ("arunachala navamani malai", "navamani malai", "necklet of nine gems"):
        "Nine Tamil verses addressed to Arunachala, composed by Bhagavan on various occasions at Virupaksha Cave; the first contrasts Siva dancing before Sakti at Chidambaram with Siva holding Sakti within Himself as the motionless column of light at Arunachala.",
    ("arunachala padikam", "arunachala patikam", "eleven verses to arunachala", "eleven verses to sri arunachala"):
        "Eleven Tamil verses addressed to Arunachala, a plea for Divine Grace, composed spontaneously by Bhagavan at Virupaksha Cave when the phrase 'Karunaiyal' ('By Thy Grace') kept ringing in his mind; the last line of each verse begins the next.",
    ("arunachala ashtakam", "eight stanzas to arunachala", "eight verses to arunachala", "eight stanzas to sri arunachala"):
        "Eight Tamil verses addressed to Arunachala, composed by Bhagavan: six while setting out on Giri Pradakshina (Ayyaswami wrote them down at Palaniswami's instruction), and two more when Narayana Reddi asked to print them; they describe the I-thought, the origin of the universe and diving into the Heart.",
    ("arunachala pancharatnam", "arunachala pancharatna", "five gems to arunachala", "five stanzas to sri arunachala"):
        "Five Sanskrit verses (Arya metre) addressed to Arunachala, composed by Bhagavan in 1917: he wrote the first, 'Karuna purna sudhabdhe' ('Ocean of nectar, full of Grace'), and at Kavyakantha Ganapati Muni's request added four more on Jnana, Yoga and Bhakti; he later rendered them into Tamil and Telugu.",
    ("five hymns to arunachala", "arunachala stuti panchakam"):
        "Bhagavan's five devotional hymns addressed to Arunachala: Akshara Mana Malai, Navamani Malai, Padikam, Ashtakam and Pancharatnam.",
    ("upadesa undiyar", "upadesa saram", "essence of instruction"):
        "Thirty verses composed by Bhagavan at Muruganar's request, as the instruction Lord Siva gives to the ritual-bound Rishis of the Daruka Forest in Muruganar's Tamil poem on that legend; written in the Tamil folk 'Undiyar' metre and later rendered by Bhagavan into Sanskrit (Upadesa Saram), Telugu and Malayalam.",
    ("ulladu narpadu", "forty verses on reality", "reality in forty verses"):
        "Forty Tamil verses on Reality by Bhagavan, his verse replies (1923-1927) to questions on non-duality from Muruganar and other devotees, arranged by Muruganar into a treatise on the world, the ego and abidance in the Self; Ganapati Muni rendered it into Sanskrit as Sat-Darshanam.",
    ("ulladu narpadu anubandham", "supplement to forty verses"):
        "The forty-verse supplement to Ulladu Narpadu: Bhagavan's Tamil translations of classical Sanskrit Vedanta verses (Yoga Vasishta, Sivanandalahari and others) with his own occasional verses, on practice, satsang and the Heart.",
    ("ekatma panchakam", "five verses on the self"):
        "Five verses on the Self composed by Bhagavan in February 1947 at Suri Nagamma's request, first in Telugu in the Tamil venba metre and then in Tamil; through images such as a drunkard forgetting who he is or the screen behind a film, they show Self-realisation as waking from a dream.",
    ("atma vidya kirtanam", "song of self-knowledge", "anma-viddai", "anma viddai"):
        "A five-stanza Tamil song composed by Bhagavan on 24 April 1927: Muruganar wrote the refrain 'Lo, very easy is Self-knowledge' and left it unfinished, and Bhagavan completed the song.",
    ("appala pattu", "appalam song", "song of the poppadum"):
        "A song composed by Bhagavan at Virupaksha Cave around 1914-1915, addressed to his Mother Alagammal when she asked him to help roll appalams; he replied with this song on making a different appalam, grinding the ego with the pestle of enquiry to attain Self-knowledge.",
    ("nan yar",):
        "Nan Yar? (Who Am I?): Bhagavan's answers, written on a slate in 1902 at Virupaksha Cave while he kept silence, to questions from M. Sivaprakasam Pillai; compiled as questions and answers and later edited by Bhagavan into a prose essay on tracing the I-thought to the Heart.",
    ("vichara sangraham",):
        "Vichara Sangraham (Self-Enquiry): Bhagavan's written answers (1900-1902) to the questions of Gambhiram Seshayya, a municipal overseer studying Raja Yoga and Jnana Yoga, covering the sheaths, breath control and absorption; later compiled into a prose treatise.",
    ("upadesa manjari",):
        "Upadesa Manjari (Spiritual Instruction): Bhagavan's answers to about 70 questions put by Sadhu Natanananda, arranged by him in four chapters and approved line by line by Bhagavan.",
    ("vivekachudamani",):
        "The Crest-Jewel of Discrimination, Adi Sankaracharya's Advaita classic, which Bhagavan translated into Tamil prose with an introductory summary for his attendant Palaniswami and other Tamil devotees.",
    ("atma bodha",):
        "Adi Sankaracharya's 68-verse Atma Bodha (Knowledge of the Self), translated by Bhagavan into Tamil venba verses so Tamil seekers could study it in traditional verse.",
    ("dakshinamurti stotram", "dakshinamurti stotra", "sri dakshinamurti stotram"):
        "Adi Sankaracharya's hymn to Lord Dakshinamurti, the silent Guru, translated by Bhagavan into simple Tamil verse at Skandasramam in 1916, with a prose preface on Dakshinamurti's silent teaching, because existing Tamil versions were in difficult metres.",
    ("guru stuti",):
        "Verses in praise of the Guru (Adi Sankaracharya) by his disciples, translated into Tamil by Bhagavan at Skandasramam in 1916.",
    ("devikalottara",):
        "Bhagavan's 85 Tamil venba verses translating the Devikalottara, a Saiva Upa-Agama in which Lord Siva instructs Goddess Parvati on formless meditation and dispassion.",
    ("sarvajnanottara", "atma sakshatkara", "atma sakshatkara prakaranam"):
        "Bhagavan's Tamil venba translation of 62 verses from the Atma Sakshatkara section of the Sarvajnanottara Agama, in which Lord Siva instructs Lord Guha (Subrahmanya) on Self-realisation.",
    ("bhagavad gita saram", "gita saram", "song celestial", "the song celestial"):
        "Forty-two verses of the Bhagavad Gita selected and re-arranged by Bhagavan, at the request of devotees including Ganapati Muni, Suri Nagamma and G.V. Subbaramayya, into a continuous discourse beginning with 'The Self is never born' (2.20).",
    ("drik drisya viveka",):
        "A Sanskrit Vedanta text (attributed to Adi Sankaracharya or Bharati Tirtha) on discriminating the seer from the seen, translated by Bhagavan into Tamil prose.",
    ("vichara mani mala", "jewel garland of enquiry"):
        "Bhagavan's Tamil prose summary of the Tamil version of Mahatma Nischaldas's Hindi Vichara Sagara, made at the request of the devotee Arunachala Mudaliar.",
    ("arunachala mahatmyam",):
        "Sanskrit verses on the glory of Arunachala that Bhagavan gathered in 1938 from five Sanskrit sources, copying out 2,659 verses in his own hand, when the temple authorities asked him to depose before a tribunal on whether the Hill came under the temple or the Government; translated into Tamil prose and published by Sri Ramanasramam in 1957.",
    ("hridaya kuhara madhye",):
        "A Sanskrit verse on the Heart, completed by Bhagavan in 1915 while he lived in Virupaksha Cave, after the young devotee Jagadiswara Sastri could write only its opening words; Bhagavan later translated it into Tamil. Ganapati Muni wove the second chapter of Sri Ramana Gita around it, the only verse of Bhagavan's in that book.",
    ("arunachala ramana",):
        "Bhagavan's Malayalam verse reply to the ascetic Amritananda Yati, who had asked in verse whether he was Vishnu, Siva, Subrahmanya or Vararuchi: Arunachala Ramana is the Paramatman playing as Consciousness in the lotus-hearts of all beings.",
    ("ekam aksharam",):
        "A verse Bhagavan wrote for D.S. Sastri (Suri Nagamma's brother) and Somasundara Swami when they asked him to write 'Om' or a precept: the One Imperishable shines of itself in the Heart at all times; how can it be written?",
}
_GLOSSARY.update({name: text for names, text in _COMPOSITIONS.items() for name in names})

def lookup(query: str, max_terms: int = 3) -> list[dict[str, str]]:
    """
    Return up to max_terms glossary entries whose keys appear in the query.
    Returns list of {"term": ..., "description": ...}.

    N8 fix: matches are sorted by term length (descending) before truncation.
    Longer terms are more specific — "self-enquiry" (12 chars) is a more
    precise match than "self" (4 chars) when a query mentions self-enquiry.
    Previously, insertion-order iteration meant early-alphabet short terms
    ("abhyasa", "absolute") could displace more relevant longer terms.
    """
    q_lower = query.lower()
    matches = []
    for term, desc in _GLOSSARY.items():
        if re.search(rf"\b{re.escape(term)}\b", q_lower):
            matches.append({"term": term, "description": desc})

    # Sort by term length descending — longer = more specific
    matches.sort(key=lambda x: len(x["term"]), reverse=True)
    # One entry per description: aliases ("the song celestial" / "song celestial") share one
    seen: set[str] = set()
    matches = [m for m in matches if not (m["description"] in seen or seen.add(m["description"]))]
    return matches[:max_terms]


_norm = lambda t: "".join(c for c in unicodedata.normalize("NFKD", t.lower()) if not unicodedata.combining(c))
_TERM_RE: dict[int, re.Pattern] = {}


def terms_in(text: str, min_len: int = 5) -> set[str]:
    """Distinct glossary terms (diacritics folded, longest match first, len >= min_len) in text."""
    if min_len not in _TERM_RE:
        terms = sorted({_norm(t) for t in _GLOSSARY if len(t) >= min_len}, key=len, reverse=True)
        _TERM_RE[min_len] = re.compile(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b")
    return set(_TERM_RE[min_len].findall(_norm(text)))


# ── Who's who: people, deities, places, events named in the query or the context ──
# data/whos_who.json; prompt_builder fills the Key terms slots the query's own terms leave free.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "whos_who.json"), encoding="utf-8") as _f:
    WHOS_WHO: list[dict] = json.load(_f)["entities"]
_fold = lambda t: "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c)).replace("’", "'")
_wnorm = lambda t: _fold(t).lower()
_WHO_BY_NAME = {_wnorm(m): e for e in WHOS_WHO for m in e["match"]}
_WHO_RE = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(_WHO_BY_NAME, key=len, reverse=True))) + r")(?!\w)", re.I)
_INITIALS = re.compile(r"[A-Z]\. ?$")   # "S. Venkataraman": someone else of that name


_NOT_PEOPLE = ("master", "place", "building", "temple", "event")   # master = Sri Ramana, checked separately


def names_in(text: str) -> list[str]:
    """whos_who names (people, deities, places, events; not Sri Ramana) named in text, in order of appearance."""
    return list(dict.fromkeys(e["name"] for m in _WHO_RE.finditer(_fold(text))
                              if (e := _WHO_BY_NAME[m.group(0).lower()])["category"] != "master"))


def people_in(text: str) -> list[str]:
    """whos_who names of the people (not Sri Ramana, places or events) named in text, in order of appearance."""
    return list(dict.fromkeys(e["name"] for m in _WHO_RE.finditer(_fold(text))
                              if (e := _WHO_BY_NAME[m.group(0).lower()])["category"] not in _NOT_PEOPLE))


def alias_words(word: str) -> set[str]:
    """Every word of every name the person called `word` goes by ("Nagamma" -> Suri, Nagamma); {word} if unknown."""
    e = _WHO_BY_NAME.get(_wnorm(word))
    return {w for n in (e["name"], *e["match"]) for w in n.split()} if e else {word}


def whos_who(query: str, texts: list[str], exclude: set[str] = frozenset(), max_n: int = 3) -> list[dict[str, str]]:
    """Who's-who entries for names in the query and texts (the retrieved chunks), ranked:
    1. in the query and in a chunk, 2. in two or more chunks, 3. in one chunk, 4. only in the query;
    ties by first appearance (query, then chunk order). Longest name wins at each position, so
    'Lakshmi Ammal' is Echammal, not Cow Lakshmi. The term shows the name as first matched, with
    the canonical name when it differs: "Nayana (Kavyakantha Ganapati Muni)". Entities whose name
    or match names are in `exclude` (lower-cased terms already sent) are skipped."""
    found: dict[str, dict] = {}   # entity name -> {e, said, order, query, chunks}
    for i, text in enumerate([query, *texts]):   # i == 0: the query
        folded = _fold(text)
        for m in _WHO_RE.finditer(folded):
            e = _WHO_BY_NAME[m.group(0).lower()]
            if e.get("not_after_initials") and _INITIALS.search(folded[max(0, m.start() - 3):m.start()]):
                continue
            if {_wnorm(e["name"]), *map(_wnorm, e["match"])} & exclude:
                continue
            f = found.setdefault(e["name"], {"e": e, "said": m.group(0), "order": len(found), "query": False, "chunks": set()})
            if i == 0:
                f["query"] = True
            else:
                f["chunks"].add(i)

    def tier(f):
        return 1 if f["query"] and f["chunks"] else 2 if len(f["chunks"]) > 1 else 3 if f["chunks"] else 4

    out = []
    for f in sorted(found.values(), key=lambda f: (tier(f), f["order"]))[:max_n]:
        e, said = f["e"], f["said"]
        term = e["name"] if _wnorm(said) == _wnorm(e["name"]) else f"{said} ({e['name']})"
        out.append({"term": term, "description": e["description"]})
    return out
