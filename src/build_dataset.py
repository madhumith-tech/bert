"""Build and validate a custom multi-domain NER dataset in CoNLL BIO format.

Sentences are authored using human-readable inline entity spans:
    [Entity Name](TYPE)
and converted into word-level BIO sequences (`train.json`, `val.json`, `test.json`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.config import DATA_DIR, ENTITY_TYPES
from src.data_utils import validate_bio_sequence

SPAN_PATTERN = re.compile(r"\[([^\[\]]+)\]\((PER|ORG|LOC|MISC)\)")
TOKEN_PATTERN = re.compile(r"\w+(?:[-']\w+)*|[.,!?;:\"'()/%$]")


def parse_annotated_sentence(annotated: str) -> tuple[list[str], list[str]]:
    """Convert `[Entity](TYPE)` markup into `(tokens, ner_tags)` BIO lists."""
    tokens: list[str] = []
    ner_tags: list[str] = []
    cursor = 0

    for match in SPAN_PATTERN.finditer(annotated):
        before = annotated[cursor : match.start()]
        for tok in TOKEN_PATTERN.findall(before):
            tokens.append(tok)
            ner_tags.append("O")

        entity_text = match.group(1)
        entity_type = match.group(2)
        if entity_type not in ENTITY_TYPES:
            raise ValueError(f"Unsupported entity type: {entity_type}")

        ent_tokens = TOKEN_PATTERN.findall(entity_text)
        if not ent_tokens:
            raise ValueError(f"Empty entity span in: {annotated}")

        for idx, tok in enumerate(ent_tokens):
            tokens.append(tok)
            prefix = "B-" if idx == 0 else "I-"
            ner_tags.append(f"{prefix}{entity_type}")

        cursor = match.end()

    tail = annotated[cursor:]
    for tok in TOKEN_PATTERN.findall(tail):
        tokens.append(tok)
        ner_tags.append("O")

    errors = validate_bio_sequence(tokens, ner_tags)
    if errors:
        raise ValueError(f"BIO validation failed for '{annotated}': {errors}")

    return tokens, ner_tags


# ---------------------------------------------------------------------------
# Curated multi-domain corpus (no sentence overlap across train / val / test)
# ---------------------------------------------------------------------------

TRAIN_ANNOTATED: list[tuple[str, str]] = [
    # --- TECH ---
    ("[Sundar Pichai](PER) unveiled [Gemini](MISC) at [Google](ORG) headquarters in [Mountain View](LOC).", "tech"),
    ("[Satya Nadella](PER) confirmed that [Microsoft](ORG) will expand its [Azure](MISC) data centers in [Dublin](LOC).", "tech"),
    ("Engineers at [Google DeepMind](ORG) in [London](LOC) published a new [AlphaFold](MISC) paper.", "tech"),
    ("[Jensen Huang](PER) presented the [Blackwell](MISC) architecture for [NVIDIA](ORG) in [San Jose](LOC).", "tech"),
    ("[OpenAI](ORG) opened a research office in [Tokyo](LOC) led by [Tadao Nagasaki](PER).", "tech"),
    ("[Linus Torvalds](PER) released [Linux](MISC) kernel updates while working from [Portland](LOC).", "tech"),
    ("Developers at [Meta](ORG) open-sourced [PyTorch](MISC) tools during a summit in [Seattle](LOC).", "tech"),
    ("[Demis Hassabis](PER) spoke about [Artificial Intelligence](MISC) safety at [University of Cambridge](ORG).", "tech"),
    ("[Apple](ORG) manufactures the [iPhone](MISC) supply chain components across [Taiwan](LOC) and [India](LOC).", "tech"),
    ("[Tim Cook](PER) visited [Bengaluru](LOC) to inspect [Apple](ORG) retail operations.", "tech"),
    ("[Yann LeCun](PER) delivered a keynote on [Transformers](MISC) at [New York University](ORG).", "tech"),
    ("[Anthropic](ORG) raised new capital in [San Francisco](LOC) to scale [Claude](MISC) models.", "tech"),
    ("[Fei-Fei Li](PER) directs the [Human-Centered AI Institute](ORG) at [Stanford University](ORG) in [California](LOC).", "tech"),
    ("[Hugging Face](ORG) hosts [BERT](MISC) checkpoints for researchers across [Europe](LOC).", "tech"),
    ("[Guido van Rossum](PER) created [Python](MISC) before later joining [Microsoft](ORG).", "tech"),
    ("[Amazon Web Services](ORG) launched a cloud region in [Singapore](LOC) on Tuesday.", "tech"),
    ("[Jeff Dean](PER) co-authored foundational [TensorFlow](MISC) research at [Google](ORG).", "tech"),
    ("[IBM](ORG) tested quantum processors at its [Yorktown Heights](LOC) laboratory.", "tech"),
    ("[Andrej Karpathy](PER) demonstrated neural network training in [Python](MISC) online.", "tech"),
    ("[Mozilla](ORG) released a security patch for [Firefox](MISC) in [Berlin](LOC).", "tech"),
    ("[Snowflake](ORG) partnered with [Databricks](ORG) ahead of the [Las Vegas](LOC) conference.", "tech"),
    ("[Dario Amodei](PER) discussed model alignment in [Washington](LOC) last week.", "tech"),
    ("[GitHub](ORG) introduced [Copilot](MISC) features written in [TypeScript](MISC).", "tech"),
    ("[Oracle](ORG) relocated several cloud engineering teams to [Austin](LOC).", "tech"),
    ("[Red Hat](ORG) supports enterprise [Kubernetes](MISC) deployments from [Raleigh](LOC).", "tech"),
    ("[Sheryl Sandberg](PER) previously served as chief operating officer at [Facebook](ORG).", "tech"),
    ("[Cloudflare](ORG) mitigated a massive network outage affecting [Frankfurt](LOC) servers.", "tech"),
    ("[Sam Altman](PER) met startup founders in [Tel Aviv](LOC) and [Paris](LOC).", "tech"),
    ("[Intel](ORG) plans to build semiconductor fabs in [Ohio](LOC) and [Germany](LOC).", "tech"),
    ("[Lisa Su](PER) led [AMD](ORG) to record server chip sales in [North America](LOC).", "tech"),
    ("Researchers fine-tuned [BERT](MISC) for clinical text extraction in [Boston](LOC).", "tech"),
    ("The [Apache Software Foundation](ORG) maintains [Spark](MISC) and [Kafka](MISC).", "tech"),
    ("[Uber](ORG) migrated its dispatching services from [San Francisco](LOC) clusters.", "tech"),
    ("[Spotify](ORG) engineers in [Stockholm](LOC) improved audio recommendation models.", "tech"),
    ("After eating a fresh apple, [Clara Chen](PER) tested her [MacBook](MISC) in [Toronto](LOC).", "tech"),

    # --- FINANCE ---
    ("[Christine Lagarde](PER) announced interest rate guidance at the [European Central Bank](ORG) in [Frankfurt](LOC).", "finance"),
    ("[Jerome Powell](PER) addressed inflation risks before the [Federal Reserve](ORG) in [Washington](LOC).", "finance"),
    ("[Jamie Dimon](PER) warned of market volatility during a [JPMorgan Chase](ORG) briefing in [New York](LOC).", "finance"),
    ("[Goldman Sachs](ORG) upgraded semiconductor stocks on the [Nasdaq](MISC) exchange.", "finance"),
    ("[Warren Buffett](PER) hosted [Berkshire Hathaway](ORG) shareholders in [Omaha](LOC).", "finance"),
    ("[BlackRock](ORG) expanded its green bond fund across [Switzerland](LOC) and [Japan](LOC).", "finance"),
    ("[Morgan Stanley](ORG) advised [Stripe](ORG) on cross-border payments in [London](LOC).", "finance"),
    ("The [World Bank](ORG) approved infrastructure loans for [Kenya](LOC) and [Ghana](LOC).", "finance"),
    ("[Janet Yellen](PER) met finance ministers during the [G20](MISC) summit in [Rio de Janeiro](LOC).", "finance"),
    ("[Visa](ORG) and [Mastercard](ORG) reported stronger holiday spending in [Canada](LOC).", "finance"),
    ("[HSBC](ORG) restructured its commercial banking division in [Hong Kong](LOC).", "finance"),
    ("[Citigroup](ORG) appointed [Jane Fraser](PER) to oversee global strategy from [Manhattan](LOC).", "finance"),
    ("The [International Monetary Fund](ORG) revised growth forecasts for [Brazil](LOC).", "finance"),
    ("[PayPal](ORG) integrated euro settlements for merchants in [Madrid](LOC).", "finance"),
    ("[Bank of America](ORG) opened a new wealth management center in [Charlotte](LOC).", "finance"),
    ("[Ray Dalio](PER) founded [Bridgewater Associates](ORG) in [Connecticut](LOC).", "finance"),
    ("[Deutsche Bank](ORG) reported quarterly earnings before the [DAX](MISC) opened.", "finance"),
    ("[Robinhood](ORG) expanded retail trading access in the [United Kingdom](LOC).", "finance"),
    ("[Barclays](ORG) financed renewable energy projects across [Scotland](LOC).", "finance"),
    ("[S&P 500](MISC) futures climbed after [TSMC](ORG) posted strong revenue in [Taipei](LOC).", "finance"),
    ("[UBS](ORG) completed its integration of [Credit Suisse](ORG) offices in [Zurich](LOC).", "finance"),
    ("[Ken Griffin](PER) expanded [Citadel](ORG) operations into [Miami](LOC).", "finance"),
    ("Investors watched [Nikkei](MISC) indices closely as [SoftBank](ORG) sold shares in [Tokyo](LOC).", "finance"),
    ("[Kristalina Georgieva](PER) urged fiscal discipline at the [IMF](ORG) spring meetings.", "finance"),
    ("The [Reserve Bank of India](ORG) kept benchmark rates unchanged in [Mumbai](LOC).", "finance"),
    ("[Revolut](ORG) secured a banking license in [Lithuania](LOC) and [Mexico](LOC).", "finance"),
    ("[Larry Fink](PER) spoke on retirement savings at the [World Economic Forum](ORG) in [Davos](LOC).", "finance"),
    ("[Vanguard](ORG) lowered fees on its [Eurozone](LOC) index funds.", "finance"),
    ("[Standard Chartered](ORG) increased trade finance volume in [Dubai](LOC).", "finance"),
    ("[Adyen](ORG) processed payments for airlines headquartered in [Amsterdam](LOC).", "finance"),

    # --- NEWS & POLITICS ---
    ("[António Guterres](PER) addressed delegates at the [United Nations](ORG) in [New York](LOC).", "news"),
    ("[The New York Times](ORG) published an investigation on urban transit in [Chicago](LOC).", "news"),
    ("[BBC](ORG) correspondents reported from [Kyiv](LOC) and [Warsaw](LOC) on Monday.", "news"),
    ("[Reuters](ORG) confirmed that trade talks resumed in [Geneva](LOC).", "news"),
    ("The [European Union](ORG) enacted the [AI Act](MISC) across member states in [Brussels](LOC).", "news"),
    ("[Ursula von der Leyen](PER) visited [Athens](LOC) to inspect solar grid investments.", "news"),
    ("Mayors from [Paris](LOC), [Milan](LOC), and [Barcelona](LOC) signed a clean air accord.", "news"),
    ("[Associated Press](ORG) photographers covered the election in [Buenos Aires](LOC).", "news"),
    ("[Amnesty International](ORG) released its annual report from [London](LOC).", "news"),
    ("The [Red Cross](ORG) delivered emergency medical kits to [Manila](LOC).", "news"),
    ("[Malala Yousafzai](PER) spoke about girls education at [Oxford University](ORG).", "news"),
    ("[Angela Merkel](PER) served as chancellor of [Germany](LOC) for sixteen years.", "news"),
    ("[The Guardian](ORG) interviewed climate scientists working in [Antarctica](LOC).", "news"),
    ("[UNESCO](ORG) added historic sites in [Peru](LOC) to its [World Heritage](MISC) list.", "news"),
    ("[Emmanuel Macron](PER) hosted diplomatic discussions at the [Élysée Palace](LOC) in [Paris](LOC).", "news"),
    ("Train operators in [Tokyo](LOC) and [Osaka](LOC) tested quieter [Shinkansen](MISC) cars.", "news"),
    ("Wildfires near [Los Angeles](LOC) prompted alerts from [CAL FIRE](ORG).", "news"),
    ("The [Washington Post](ORG) covered budget negotiations on [Capitol Hill](LOC).", "news"),
    ("[George Washington](PER) served as the first president of the [United States](LOC).", "news"),
    ("[Al Jazeera](ORG) broadcast live coverage from [Doha](LOC) and [Cairo](LOC).", "news"),
    ("Port authorities in [Rotterdam](LOC) expanded automated cargo terminals.", "news"),
    ("[Jacinda Ardern](PER) represented [New Zealand](LOC) at international forums.", "news"),
    ("[Human Rights Watch](ORG) submitted testimony to lawmakers in [Ottawa](LOC).", "news"),
    ("[Bloomberg](ORG) opened a bureau in [Seoul](LOC) covering Asian supply chains.", "news"),
    ("Heavy snow disrupted flights at [Denver](LOC) and [Minneapolis](LOC) airports.", "news"),
    ("[Narendra Modi](PER) inaugurated a metro rail corridor in [New Delhi](LOC).", "news"),
    ("Lawmakers in [Canberra](LOC) debated cybersecurity rules for [Australia](LOC).", "news"),
    ("The [World Health Organization](ORG) monitored vaccine distribution in [Nairobi](LOC).", "news"),
    ("[CNN](ORG) aired a documentary filmed along the [Amazon](LOC) river basin.", "news"),
    ("Voters in [Chile](LOC) approved municipal transit funding on Sunday.", "news"),

    # --- SCIENCE ---
    ("[Marie Curie](PER) won two [Nobel Prize](MISC) awards for physics and chemistry in [France](LOC).", "science"),
    ("[NASA](ORG) launched the [James Webb Space Telescope](MISC) with support from [ESA](ORG).", "science"),
    ("[CERN](ORG) physicists analyzed proton collisions beneath [Geneva](LOC).", "science"),
    ("[Jennifer Doudna](PER) pioneered [CRISPR](MISC) gene editing at [UC Berkeley](ORG).", "science"),
    ("[Emmanuelle Charpentier](PER) led bacterial genetics research in [Berlin](LOC).", "science"),
    ("[SpaceX](ORG) launched a [Falcon 9](MISC) rocket from [Cape Canaveral](LOC).", "science"),
    ("Oceanographers at [Woods Hole](ORG) mapped currents across the [Atlantic Ocean](LOC).", "science"),
    ("[Albert Einstein](PER) developed general relativity before moving to [Princeton](LOC).", "science"),
    ("[Katalin Karikó](PER) researched [mRNA](MISC) therapeutics at the [University of Pennsylvania](ORG).", "science"),
    ("[Jane Goodall](PER) studied wild chimpanzees in [Tanzania](LOC) for decades.", "science"),
    ("[Caltech](ORG) astronomers detected gravitational waves from [Pasadena](LOC).", "science"),
    ("[Nikola Tesla](PER) designed alternating current motors after emigrating from [Europe](LOC).", "science"),
    ("[JAXA](ORG) landed a lunar probe built by engineers near [Tokyo](LOC).", "science"),
    ("[Rosalind Franklin](PER) captured key [DNA](MISC) diffraction images at [King's College London](ORG).", "science"),
    ("Biologists at [ETH Zurich](ORG) modeled protein folding in [Switzerland](LOC).", "science"),
    ("[Alan Turing](PER) formalized computation theory at [Manchester](LOC).", "science"),
    ("[Blue Origin](ORG) tested rocket engines at its facility in [Texas](LOC).", "science"),
    ("Glaciologists monitored ice shelves in [Greenland](LOC) using [Copernicus](MISC) satellites.", "science"),
    ("[Svante Pääbo](PER) sequenced ancient genomes at the [Max Planck Institute](ORG) in [Leipzig](LOC).", "science"),
    ("Marine researchers in [Monterey](LOC) tagged blue whales in the [Pacific Ocean](LOC).", "science"),
    ("[ISRO](ORG) launched the [Chandrayaan-3](MISC) mission from [Sriharikota](LOC).", "science"),
    ("[Ada Lovelace](PER) wrote early algorithms in [London](LOC).", "science"),
    ("[Johns Hopkins University](ORG) published epidemiological data from [Baltimore](LOC).", "science"),
    ("Botanists cataloged orchids in [Costa Rica](LOC) and [Colombia](LOC).", "science"),
    ("Geologists recorded seismic tremors across [Iceland](LOC) yesterday.", "science"),
    ("[tu youyou](PER) discovered [artemisinin](MISC) therapies in [Beijing](LOC).".replace("tu youyou", "Tu Youyou"), "science"),
    ("[MIT](ORG) researchers built a solar desalination prototype in [Cambridge](LOC).", "science"),
    ("[Fermilab](ORG) upgraded particle detectors outside [Chicago](LOC).", "science"),
    ("Archaeologists uncovered bronze artifacts near [Athens](LOC) and [Rome](LOC).", "science"),
    ("[Richard Feynman](PER) taught quantum electrodynamics in [California](LOC).", "science"),

    # --- SPORTS ---
    ("[Lionel Messi](PER) scored twice for [Inter Miami](ORG) in [Florida](LOC).", "sports"),
    ("[Real Madrid](ORG) defeated [Bayern Munich](ORG) in the [Champions League](MISC) semifinal.", "sports"),
    ("[Serena Williams](PER) won multiple [US Open](MISC) titles in [New York](LOC).", "sports"),
    ("[Novak Djokovic](PER) lifted the [Wimbledon](MISC) trophy in [London](LOC).", "sports"),
    ("[Manchester City](ORG) clinched the [Premier League](MISC) championship in [England](LOC).", "sports"),
    ("[Iga Świątek](PER) dominated clay court matches at [Roland Garros](MISC) in [Paris](LOC).", "sports"),
    ("[LeBron James](PER) played for the [Los Angeles Lakers](ORG) against [Boston Celtics](ORG).", "sports"),
    ("[FIFA](ORG) announced [World Cup](MISC) host stadiums across [Mexico](LOC) and [Canada](LOC).", "sports"),
    ("[Simone Biles](PER) earned gold medals at the [Olympic Games](MISC) in [Paris](LOC).", "sports"),
    ("[Max Verstappen](PER) drove for [Red Bull Racing](ORG) during the [Formula 1](MISC) race in [Monaco](LOC).", "sports"),
    ("[Virat Kohli](PER) batted for [India](LOC) during the match in [Melbourne](LOC).", "sports"),
    ("[FC Barcelona](ORG) signed young midfielders trained in [Spain](LOC).", "sports"),
    ("[Shohei Ohtani](PER) hit home runs for the [Los Angeles Dodgers](ORG) in [California](LOC).", "sports"),
    ("[Lewis Hamilton](PER) raced at [Silverstone](LOC) in [Britain](LOC).", "sports"),
    ("[Michael Jordan](PER) won six [NBA](MISC) championships with the [Chicago Bulls](ORG).", "sports"),
    ("Athletes from [Kenya](LOC) and [Ethiopia](LOC) led the [Boston Marathon](MISC).", "sports"),
    ("[Arsenal](ORG) hosted [Liverpool](ORG) on a rainy afternoon in [London](LOC).", "sports"),
    ("[Rafael Nadal](PER) trained in [Mallorca](LOC) ahead of the tournament.", "sports"),
    ("[Golden State Warriors](ORG) drafted guards from [North Carolina](LOC).", "sports"),
    ("[Carlos Alcaraz](PER) won the [Madrid Open](MISC) in front of [Spanish](MISC) fans.", "sports"),
    ("[UEFA](ORG) scheduled [Euro 2024](MISC) fixtures across [Munich](LOC) and [Hamburg](LOC).", "sports"),
    ("[Megan Rapinoe](PER) played in the [Women's World Cup](MISC) in [Sydney](LOC).", "sports"),
    ("[New York Yankees](ORG) faced the [Houston Astros](ORG) in [Texas](LOC).", "sports"),
    ("[Ferrari](ORG) unveiled its [Formula 1](MISC) car in [Maranello](LOC).", "sports"),
    ("[Pat Cummins](PER) captained [Australia](LOC) in the test series at [Lord's](LOC).", "sports"),
    ("[PSG](ORG) transferred strikers to clubs in [Italy](LOC).", "sports"),
    ("[Naomi Osaka](PER) competed in the [Australian Open](MISC) in [Melbourne](LOC).", "sports"),
    ("[Kansas City Chiefs](ORG) won the [Super Bowl](MISC) in [Las Vegas](LOC).", "sports"),
    ("Swimmers from [Sweden](LOC) set regional records in [Budapest](LOC).", "sports"),
    ("[Giannis Antetokounmpo](PER) represents [Milwaukee Bucks](ORG) and [Greece](LOC).", "sports"),
]

VAL_ANNOTATED: list[tuple[str, str]] = [
    ("[Sundar Pichai](PER) met developers at [Google](ORG) in [Zurich](LOC).", "tech"),
    ("[Hugging Face](ORG) released [BERT](MISC) evaluation benchmarks in [Paris](LOC).", "tech"),
    ("[Nvidia](ORG) and [Microsoft](ORG) optimized [PyTorch](MISC) workloads in [Seattle](LOC).", "tech"),
    ("[Elena Rostova](PER) joined [DeepMind](ORG) after graduating from [Stanford University](ORG).", "tech"),
    ("[Oracle](ORG) signed cloud contracts with hospitals in [Boston](LOC).", "tech"),
    ("[Databricks](ORG) opened an engineering hub in [Amsterdam](LOC).", "tech"),
    ("Fresh green apples were sold outside [Apple](ORG) Park in [Cupertino](LOC).", "tech"),
    ("[Samsung](ORG) expanded chip packaging plants near [Seoul](LOC).", "tech"),
    ("[Bank of England](ORG) officials spoke in [London](LOC) about [FTSE 100](MISC) liquidity.", "finance"),
    ("[Goldman Sachs](ORG) analysts in [New York](LOC) reviewed [S&P 500](MISC) margins.", "finance"),
    ("[Stripe](ORG) enabled instant payouts for startups in [Dublin](LOC) and [Singapore](LOC).", "finance"),
    ("[Christine Lagarde](PER) attended [IMF](ORG) panels in [Washington](LOC).", "finance"),
    ("[PayPal](ORG) partnered with banks across [Germany](LOC).", "finance"),
    ("[BlackRock](ORG) opened a research desk in [Tokyo](LOC).", "finance"),
    ("[Reuters](ORG) reported from [Geneva](LOC) on [World Health Organization](ORG) funding.", "news"),
    ("[BBC](ORG) aired interviews recorded in [Edinburgh](LOC) and [Belfast](LOC).", "news"),
    ("[United Nations](ORG) envoys met in [Nairobi](LOC) to draft climate targets.", "news"),
    ("The [European Union](ORG) fined social platforms in [Brussels](LOC).", "news"),
    ("[The New York Times](ORG) profiled transit planners in [Montreal](LOC).", "news"),
    ("Heavy rains flooded highways between [Bangkok](LOC) and [Chiang Mai](LOC).", "news"),
    ("[NASA](ORG) and [JAXA](ORG) collaborated on orbital experiments above [Japan](LOC).", "science"),
    ("[CERN](ORG) engineers calibrated magnets in [Switzerland](LOC).", "science"),
    ("[Jennifer Doudna](PER) presented [CRISPR](MISC) trials in [San Francisco](LOC).", "science"),
    ("[MIT](ORG) biologists published cell atlases from [Cambridge](LOC).", "science"),
    ("[SpaceX](ORG) recovered a [Falcon 9](MISC) booster off [Florida](LOC).", "science"),
    ("Astronomers in [Chile](LOC) observed distant galaxies using [ALMA](MISC).", "science"),
    ("[Lionel Messi](PER) trained with [Inter Miami](ORG) before the match in [Atlanta](LOC).", "sports"),
    ("[Real Madrid](ORG) traveled to [London](LOC) for the [Champions League](MISC) final.", "sports"),
    ("[Iga Świątek](PER) won hard-court matches in [Indian Wells](LOC).", "sports"),
    ("[Ferrari](ORG) and [Red Bull Racing](ORG) tested tires at [Barcelona](LOC).", "sports"),
    ("[Virat Kohli](PER) scored a century in [Mumbai](LOC) during the [World Cup](MISC).", "sports"),
    ("[Boston Celtics](ORG) defeated [Miami Heat](ORG) in [Massachusetts](LOC).", "sports"),
    ("Tourists traveled to [Jordan](LOC) to visit historic monuments in [Petra](LOC).", "news"),
    ("[Tesla](ORG) opened battery factories near [Austin](LOC) and [Berlin](LOC).", "tech"),
    ("[Marco Rossi](PER) directed renewable energy research at [Politecnico di Milano](ORG) in [Italy](LOC).", "science"),
    ("[Kylian Mbappé](PER) signed with [Real Madrid](ORG) after leaving [Paris](LOC).", "sports"),
]

# Test set intentionally introduces unseen entities, polysemy, and multi-word spans
# so both pre-trained BERT and fine-tuned BERT face realistic generalization challenges.
TEST_ANNOTATED: list[tuple[str, str]] = [
    # Unseen names + orgs + locations + polysemous tokens
    ("[Arvind Krishna](PER) announced [IBM](ORG) hybrid cloud investments in [Bengaluru](LOC).", "tech"),
    ("[Mistral AI](ORG) trained open-weight models in [Paris](LOC) using [PyTorch](MISC).", "tech"),
    ("[Grace Hopper](PER) pioneered compiler design while working in [New York](LOC).", "tech"),
    ("[Shopify](ORG) scaled checkout services from [Ottawa](LOC) to [Tokyo](LOC).", "tech"),
    ("[Cohere](ORG) deployed multilingual [Transformers](MISC) for enterprises in [Toronto](LOC).", "tech"),
    ("When [Amazon](ORG) expanded logistics in [Brazil](LOC), scientists warned about the [Amazon](LOC) forest.", "tech"),
    ("An engineer dropped an apple beside his [iPad](MISC) inside the [Apple](ORG) store in [Osaka](LOC).", "tech"),
    ("[Taiwan Semiconductor Manufacturing](ORG) built wafer lines in [Phoenix](LOC).", "tech"),
    ("[Palantir](ORG) moved corporate offices from [Palo Alto](LOC) to [Denver](LOC).", "tech"),
    ("[Linus Torvalds](PER) reviewed [Linux](MISC) patches submitted from [Helsinki](LOC).", "tech"),

    ("[Nirmala Sitharaman](PER) presented fiscal updates in [New Delhi](LOC).", "finance"),
    ("[Morgan Stanley](ORG) and [UBS](ORG) led bond issuances in [Zurich](LOC).", "finance"),
    ("[Federal Reserve](ORG) economists in [Chicago](LOC) analyzed [Nasdaq](MISC) valuations.", "finance"),
    ("[Klarna](ORG) expanded consumer credit services across [Sweden](LOC) and [Germany](LOC).", "finance"),
    ("[Bank of Japan](ORG) policy shifted bond yields in [Tokyo](LOC).", "finance"),
    ("[Ajay Banga](PER) spoke at the [World Bank](ORG) forum in [Washington](LOC).", "finance"),
    ("[Charles Schwab](ORG) relocated brokerage operations to [Westlake](LOC) in [Texas](LOC).", "finance"),
    ("[AIG](ORG) underwrote maritime insurance in [Singapore](LOC) and [Rotterdam](LOC).", "finance"),
    ("[Warren Buffett](PER) trimmed [Apple](ORG) holdings during the fourth quarter.", "finance"),
    ("[European Central Bank](ORG) supervisors met in [Frankfurt](LOC) to inspect [Eurozone](LOC) banks.", "finance"),

    ("[Amal Clooney](PER) argued human rights cases before courts in [The Hague](LOC).", "news"),
    ("[Associated Press](ORG) reporters filed dispatches from [Beirut](LOC) and [Amman](LOC).", "news"),
    ("Officials from [Jordan](LOC) and [Egypt](LOC) met diplomats in [Cairo](LOC).", "news"),
    ("[The Washington Post](ORG) examined rail safety in [Washington](LOC).", "news"),
    ("[UNICEF](ORG) delivered school supplies to [Dhaka](LOC) and [Kathmandu](LOC).", "news"),
    ("[Claudia Sheinbaum](PER) addressed infrastructure plans in [Mexico City](LOC).", "news"),
    ("[Financial Times](ORG) journalists covered energy policy in [Oslo](LOC).", "news"),
    ("[Doctors Without Borders](ORG) established clinics near [Khartoum](LOC).", "news"),
    ("[Kyodo News](ORG) reported ferry delays near [Sapporo](LOC).", "news"),
    ("The [African Union](ORG) convened summits in [Addis Ababa](LOC).", "news"),

    ("[Kip Thorne](PER) collaborated with [LIGO](ORG) observatories in [Louisiana](LOC).", "science"),
    ("[ESA](ORG) launched the [Euclid](MISC) space telescope from [Florida](LOC).", "science"),
    ("[Max Planck Institute](ORG) biologists mapped coral reefs near [Okinawa](LOC).", "science"),
    ("[Venki Ramakrishnan](PER) studied ribosome structures at [Cambridge](LOC).", "science"),
    ("[University of Tokyo](ORG) physicists tested neutrino detectors in [Kamioka](LOC).", "science"),
    ("[Broad Institute](ORG) researchers refined [CRISPR](MISC) diagnostics in [Massachusetts](LOC).", "science"),
    ("[Roscosmos](ORG) coordinated orbital docking with [NASA](ORG).", "science"),
    ("[Subrahmanyan Chandrasekhar](PER) conducted astrophysics research at [University of Chicago](ORG).", "science"),
    ("[Pasteur Institute](ORG) virologists monitored seasonal strains in [Paris](LOC).", "science"),
    ("[Rocket Lab](ORG) launched [Electron](MISC) payloads from [New Zealand](LOC).", "science"),

    ("[Jude Bellingham](PER) scored for [Real Madrid](ORG) at [Santiago Bernabéu](LOC).", "sports"),
    ("[Coco Gauff](PER) won the [US Open](MISC) singles final in [New York](LOC).", "sports"),
    ("[McLaren](ORG) challenged [Ferrari](ORG) during the [Formula 1](MISC) weekend in [Suzuka](LOC).", "sports"),
    ("[Jannik Sinner](PER) captured the [Australian Open](MISC) title in [Melbourne](LOC).", "sports"),
    ("[Bayer Leverkusen](ORG) won the [Bundesliga](MISC) unbeaten in [Germany](LOC).", "sports"),
    ("[Babar Azam](PER) captained [Pakistan](LOC) in matches held in [Lahore](LOC).", "sports"),
    ("[Denver Nuggets](ORG) faced [Minnesota Timberwolves](ORG) in the [NBA](MISC) playoffs.", "sports"),
    ("[Caitlin Clark](PER) joined [Indiana Fever](ORG) after starring in [Iowa](LOC).", "sports"),
    ("[Inter Milan](ORG) celebrated the [Serie A](MISC) title in [Milan](LOC).", "sports"),
    ("[Eliud Kipchoge](PER) won marathons in [Berlin](LOC) and [Tokyo](LOC).", "sports"),
]


def build_split(
    annotated_items: list[tuple[str, str]], split_prefix: str
) -> list[dict[str, Any]]:
    """Parse a list of `(annotated_sentence, domain)` into validated records."""
    records: list[dict[str, Any]] = []
    for idx, (text, domain) in enumerate(annotated_items, start=1):
        tokens, ner_tags = parse_annotated_sentence(text)
        records.append(
            {
                "id": f"{split_prefix}_{idx:03d}",
                "domain": domain,
                "tokens": tokens,
                "ner_tags": ner_tags,
            }
        )
    return records


def generate_and_save_dataset(data_dir: Path = DATA_DIR) -> dict[str, list[dict[str, Any]]]:
    """Generate train, val, and test JSON datasets and save them under `data_dir`."""
    data_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": build_split(TRAIN_ANNOTATED, "train"),
        "val": build_split(VAL_ANNOTATED, "val"),
        "test": build_split(TEST_ANNOTATED, "test"),
    }

    # Verify zero duplicate token sequences across splits
    seen_sentences: dict[tuple[str, ...], str] = {}
    for split_name, records in splits.items():
        for rec in records:
            key = tuple(t.lower() for t in rec["tokens"])
            if key in seen_sentences:
                raise ValueError(
                    f"Duplicate sentence found in {split_name} ({rec['id']}) already in {seen_sentences[key]}."
                )
            seen_sentences[key] = f"{split_name}:{rec['id']}"

        out_path = data_dir / f"{split_name}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

    return splits


if __name__ == "__main__":
    generated = generate_and_save_dataset()
    for name, recs in generated.items():
        print(f"Saved {name}: {len(recs)} sentences")
