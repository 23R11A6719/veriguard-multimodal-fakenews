import pickle
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from app.config import ENSEMBLE_MODEL_PATH
from app.services.database import init_db, upsert_fact_check

SEED_FACT_CHECKS = [
    {
        "claim": "Federal Reserve is secretly shutting down commercial bank withdrawals and freezing private savings accounts",
        "verdict": "False",
        "source": "AFP Fact Check",
        "category": "Finance",
        "explanation": "The Federal Reserve and FDIC confirmed no bank withdrawal freeze exists; FDIC deposit insurance continues up to $250,000 per depositor.",
        "url": "https://factcheck.afp.com",
    },
    {
        "claim": "Elon Musk announces direct giveaway of 10000 Bitcoin to everyone who scans a QR code",
        "verdict": "False",
        "source": "Reuters Fact Check",
        "category": "Crypto / Tech",
        "explanation": "Deepfake videos and spoofed accounts frequently impersonate public figures promising doubled crypto returns as an advance-fee scam.",
        "url": "https://reuters.com/fact-check",
    },
    {
        "claim": "5G mobile cellular towers transmit biological coronavirus particles through high frequency radio waves",
        "verdict": "False",
        "source": "AFP Fact Check",
        "category": "Health / Tech",
        "explanation": "Viruses are biological pathogens that cannot propagate over electromagnetic radio frequencies.",
        "url": "https://factcheck.afp.com",
    },
    {
        "claim": "Drinking boiled lemon water or colloidal silver provides a 100 percent cure for cancer",
        "verdict": "False",
        "source": "World Health Organization",
        "category": "Health",
        "explanation": "Clinical medical evidence shows neither lemon water nor colloidal silver cures cancer; colloidal silver can cause argyria and organ toxicity.",
        "url": "https://who.int",
    },
    {
        "claim": "Microscopic RFID tracking microchips are secretly added into routine influenza vaccines",
        "verdict": "False",
        "source": "PolitiFact",
        "category": "Health",
        "explanation": "Standard vaccine needle gauges cannot deliver wireless RFID transponders, and vaccine formulations are publicly audited by regulators.",
        "url": "https://politifact.com",
    },
    {
        "claim": "NASA warns planet Earth will experience six continuous days of total darkness due to solar storm",
        "verdict": "False",
        "source": "Snopes",
        "category": "Science",
        "explanation": "Recurring internet hoax; NASA has confirmed solar storms cannot block sunlight or cause multi-day planetary blackouts.",
        "url": "https://snopes.com",
    },
    {
        "claim": "Internal Revenue Service forgiving all citizen credit card debt under secret executive order",
        "verdict": "False",
        "source": "Snopes",
        "category": "Finance",
        "explanation": "No executive order or IRS program cancels private consumer credit card debt. Fraudulent links harvest personal banking data.",
        "url": "https://snopes.com",
    },
    {
        "claim": "Government passes law requiring citizens to wear tin foil hats during satellite flyovers",
        "verdict": "Satire",
        "source": "Satirical Publication Archive",
        "category": "Satire",
        "explanation": "Originates from satirical comedy content later reshared out of context as literal news.",
        "url": "https://theonion.com",
    },
    {
        "claim": "Federal Reserve holds or adjusts benchmark interest rate following policy meeting to manage inflation",
        "verdict": "Verified",
        "source": "Associated Press",
        "category": "Finance",
        "explanation": "Standard monetary policy reporting based on official FOMC statements.",
        "url": "https://apnews.com",
    },
    {
        "claim": "NASA James Webb Space Telescope detects atmospheric carbon dioxide and water vapor on exoplanet",
        "verdict": "Verified",
        "source": "NASA / Nature",
        "category": "Science",
        "explanation": "Peer-reviewed spectroscopic findings published by the James Webb Space Telescope science team.",
        "url": "https://nasa.gov",
    },
    {
        "claim": "World Health Organization publishes updated global clinical guidelines for cardiovascular disease prevention",
        "verdict": "Verified",
        "source": "World Health Organization",
        "category": "Health",
        "explanation": "Official public health technical guidance published by the WHO.",
        "url": "https://who.int",
    },
    {
        "claim": "European Central Bank adjusts key deposit facility rate amid easing eurozone inflation pressures",
        "verdict": "Verified",
        "source": "Reuters",
        "category": "Finance",
        "explanation": "Official ECB monetary policy announcement verified by major financial wire services.",
        "url": "https://reuters.com",
    },
]

# Label 0 = Fake / Disinformation / Clickbait / Deepfake hoax
# Label 1 = Real / Credible / Attributed journalistic reporting
TRAINING_DATA = [
    # --- FAKE / DISINFORMATION (0) ---
    ("SHOCKING: Federal Reserve caught secretly bankrupting banks to force digital dollar!", 0),
    ("100% Miracle cure discovered that big pharma is desperate to hide from you! Act now!", 0),
    ("5G towers are secretly radiating citizens with bioweapons! Share before deleted!", 0),
    ("You won't believe what Elon Musk just revealed about Bitcoin giveaway! Click here!", 0),
    ("ALERT: Government orders all citizens to surrender gold and savings accounts immediately!", 0),
    ("NASA whistleblower leaks terrifying footage of alien mothership approaching Earth!", 0),
    ("Doctors hate this one simple trick that destroys diabetes in 48 hours guaranteed!", 0),
    ("Leaked documents expose evil conspiracy by global elites to replace meat with bugs!", 0),
    ("EMERGENCY BROADCAST: All water supplies poisoned by international cabal, wake up!", 0),
    ("Breaking: World economic forum declares private car ownership illegal starting tomorrow!", 0),
    ("Secret order signed to cancel credit card debt for anyone who clicks this link!", 0),
    ("Mind-blowing truth exposed: The moon is hollow and controlled by ancient reptiles!", 0),
    ("URGENT: Vaccines contain GPS microchips to track every citizen's movements!", 0),
    ("Celebrity dead after exposing secret Hollywood syndicate! Mainstream media completely silent!", 0),
    ("BOMBSHELL: Hidden camera catches tech billionaire admitting depopulation master plan!", 0),
    ("The dollar has officially collapsed! Buy this miracle crypto coin before midnight!", 0),
    ("Government introduces secret tax on breathing air in shocking new climate bill!", 0),
    ("Scientists stunned as ancient 50000 year old giant frozen alien awakens in Antarctica!", 0),
    ("They don't want you to know the shocking secret to infinite free electricity with magnets!", 0),
    ("WARNING: Drinking tap water turns your blood acidic, only this magic salt cures it!", 0),
    ("Secret memo reveals military plans to fake an asteroid strike to cancel elections!", 0),
    ("BREAKING VIDEO: Famous president caught on deepfake audio ordering nuclear strike tonight!", 0),
    ("Unbelievable scandal: Central bank secretly printing trillion dollar bills for elites only!", 0),
    ("Share immediately before censorship deletes this proof that gravity is a total hoax!", 0),
    ("Miracle herbal tea regenerates human organs overnight, hospitals furious over lost profits!", 0),
    ("URGENT ALERT: Smartphones will explode at 3 AM due to secret government frequency test!", 0),
    ("Exposed forever: Chemtrails proven to contain mind-control nanobots in leaked audio!", 0),
    ("Shocking video shows cloned politicians replacing world leaders behind closed doors!", 0),
    ("Act now! Scan this QR code in the video to claim your free $50000 stimulus payout!", 0),
    ("Insane discovery: Drinking vinegar and baking soda reverses aging by 30 years instantly!", 0),
    ("Mainstream media hides truth: Giant underground city found beneath desert pyramid!", 0),
    ("CRITICAL WARNING: Cash ATMs disabled nationwide starting Monday morning, withdraw all money!", 0),
    ("Bizarre trick lets you charge your electric car forever using two AA batteries!", 0),
    ("Viral clip exposes fake moon landing stage discovered inside secret Nevada bunker!", 0),
    ("Sinister plot revealed: Grocery stores injecting synthetic toxins into apples to control minds!", 0),

    # --- REAL / VERIFIED JOURNALISM (1) ---
    ("Federal Reserve holds benchmark interest rate steady at 5.25 percent following policy meeting.", 1),
    ("U.S. employers added 175,000 jobs in April as unemployment rate ticked up to 3.9 percent, Bureau of Labor Statistics reports.", 1),
    ("European Central Bank lowers deposit facility rate by 25 basis points amid easing inflation pressures.", 1),
    ("NASA's James Webb Space Telescope observes earliest known galaxy formed 290 million years after Big Bang.", 1),
    ("Apple reports quarterly revenue of $90.8 billion, driven by services growth and iPad sales.", 1),
    ("World Health Organization publishes updated global guidelines for cardiovascular disease prevention.", 1),
    ("Treasury yields fall as investors evaluate latest consumer price index data, according to Reuters.", 1),
    ("Researchers at MIT develop lightweight carbon-nanotube solar cell capable of printing on surfaces.", 1),
    ("Federal court upholds environmental regulations restricting particulate emissions from industrial plants.", 1),
    ("Boeing completes commercial spacecraft flight test, successfully docking with International Space Station.", 1),
    ("Bank of England warns economic growth may remain subdued throughout next fiscal quarter.", 1),
    ("Pfizer and BioNTech announce clinical trial results for combined mRNA influenza and Covid-19 vaccine.", 1),
    ("French authorities announce expansion of high-speed rail network connecting regional business hubs.", 1),
    ("Semiconductor manufacturers increase capital investments in domestic chip fabrication facilities.", 1),
    ("United Nations climate summit negotiators reach preliminary agreement on international carbon offset rules.", 1),
    ("Japan's central bank ends negative interest rate regime following sustained wage growth discussions.", 1),
    ("Consumer spending rose 0.2 percent last month according to Commerce Department economic report.", 1),
    ("FDA approves novel monoclonal antibody therapy for early-stage Alzheimer's disease treatment.", 1),
    ("Alphabet reports double-digit growth in cloud computing division operating profits.", 1),
    ("International Energy Agency projects renewable power capacity will triple globally by 2030.", 1),
    ("Supreme Court hears oral arguments in trademark dispute concerning internet domain registrations.", 1),
    ("Retail sales remained resilient during holiday shopping season according to National Retail Federation survey.", 1),
    ("European Union lawmakers approve landmark artificial intelligence transparency framework after negotiations.", 1),
    ("National Weather Service issues coastal flood advisory ahead of approaching Atlantic storm system.", 1),
    ("University of Oxford researchers publish peer-reviewed trial data on malaria vaccine efficacy.", 1),
    ("Ministry of Finance releases annual fiscal budget projection showing moderate deficit reduction.", 1),
    ("Associated Press reports bipartisan Senate committee advanced cybersecurity infrastructure legislation.", 1),
    ("International Monetary Fund revises global GDP growth forecast slightly upward to 3.2 percent.", 1),
    ("Automakers report steady growth in hybrid vehicle deliveries during third quarter earnings calls.", 1),
    ("Geological Survey records magnitude 5.4 offshore earthquake with no tsunami warning issued.", 1),
    ("Department of Transportation awards $1.2 billion in grants for regional bridge modernization.", 1),
    ("World Meteorological Organization confirms record global ocean surface temperatures in annual climate review.", 1),
    ("Central bank governor states inflation expectations remain anchored during parliamentary testimony.", 1),
    ("Peer-reviewed study in Nature Medicine highlights improved early screening for pancreatic cancer.", 1),
    ("Port authorities report container shipping volumes normalized following seasonal supply chain adjustments.", 1),
]


def build_ensemble_pipeline() -> Pipeline:
    """Builds a multi-model scikit-learn NLP ensemble over word and character TF-IDF features."""
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    stop_words="english",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
        ]
    )

    lr_calibrated = CalibratedClassifierCV(
        estimator=LogisticRegression(C=2.5, max_iter=1000, random_state=42),
        cv=3,
    )
    nb_clf = ComplementNB(alpha=0.5)
    svm_calibrated = CalibratedClassifierCV(
        estimator=LinearSVC(C=1.0, random_state=42),
        cv=3,
    )

    ensemble = VotingClassifier(
        estimators=[
            ("logistic_regression", lr_calibrated),
            ("complement_nb", nb_clf),
            ("linear_svc", svm_calibrated),
        ],
        voting="soft",
        weights=[2.0, 1.0, 1.5],
    )

    return Pipeline([("features", features), ("ensemble", ensemble)])


def train_and_seed() -> None:
    init_db()

    for fc in SEED_FACT_CHECKS:
        upsert_fact_check(
            claim=fc["claim"],
            verdict=fc["verdict"],
            source=fc["source"],
            category=fc["category"],
            explanation=fc["explanation"],
            url=fc.get("url", ""),
        )

    texts = [item[0] for item in TRAINING_DATA]
    labels = [item[1] for item in TRAINING_DATA]

    pipeline = build_ensemble_pipeline()
    pipeline.fit(texts, labels)

    with open(ENSEMBLE_MODEL_PATH, "wb") as mf:
        pickle.dump(pipeline, mf)


if __name__ == "__main__":
    train_and_seed()
    print(f"Trained ensemble model saved to {ENSEMBLE_MODEL_PATH}")
