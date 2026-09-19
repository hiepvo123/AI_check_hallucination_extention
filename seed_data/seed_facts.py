"""
Seed Data - Atomic Facts cho RAG Knowledge Base
=================================================
Chạy file này MỘT LẦN trước khi đưa cho nhóm bạn, để hệ thống có
"nền tảng sự thật" đủ phong phú để detect hallucination ngay từ đầu.

Chia thành 8 domain:
  1. Khoa học & Công nghệ         (AI/LLM hay bịa nhất)
  2. Lập trình & CS               (câu hỏi dev thường gặp)
  3. Lịch sử & Địa lý             (AI hay nhầm năm tháng)
  4. Y học & Sức khỏe             (AI bịa thông tin nguy hiểm)
  5. AI / Machine Learning        (liên quan trực tiếp đến thesis)
  6. Kinh tế & Doanh nghiệp       (số liệu AI hay sai)
  7. Việt Nam                     (AI hay sai về VN nhất)
  8. Toán học & Logic             (công thức AI hay bịa)

Usage:
    python seed_data/seed_facts.py

Sau đó kiểm tra:
    curl http://localhost:8000/stats
"""

import sys, os, requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

LOCAL_API = "http://localhost:8000"

# ============================================================
# 1. KHOA HỌC & CÔNG NGHỆ
# ============================================================
SCIENCE_FACTS = [
    # --- Original 15 ---
    "Water (H2O) boils at 100 degrees Celsius (212°F) at standard atmospheric pressure (1 atm, sea level).",
    "Water freezes at 0 degrees Celsius (32°F) at standard atmospheric pressure.",
    "The speed of light in a vacuum is approximately 299,792,458 meters per second (about 3×10^8 m/s).",
    "The Earth orbits the Sun at an average distance of about 150 million kilometers (1 Astronomical Unit).",
    "DNA (deoxyribonucleic acid) carries genetic information in all living organisms and many viruses.",
    "The human body has 206 bones in adulthood.",
    "The chemical formula for table salt (sodium chloride) is NaCl.",
    "Photosynthesis converts carbon dioxide (CO2) and water (H2O) into glucose (C6H12O6) and oxygen (O2) using sunlight.",
    "Newton's second law of motion states: Force = mass × acceleration (F = ma).",
    "Einstein's mass-energy equivalence formula is E = mc², where c is the speed of light.",
    "The periodic table has 118 confirmed chemical elements as of 2024.",
    "The human genome contains approximately 3 billion base pairs of DNA.",
    "Gravity on Earth's surface is approximately 9.8 m/s² (often rounded to 9.81 m/s²).",
    "The atmosphere of Earth is approximately 78% nitrogen, 21% oxygen, and 1% other gases.",
    "Sound travels at approximately 343 meters per second in dry air at 20°C.",
    # --- New 20 ---
    "The human eye can distinguish approximately 10 million different colors.",
    "Absolute zero is -273.15°C or 0 Kelvin — the lowest theoretically possible temperature.",
    "The nucleus of an atom contains protons and neutrons; electrons orbit in shells around the nucleus.",
    "Carbon-14 is a radioactive isotope used in carbon dating to estimate the age of organic materials.",
    "The Milky Way galaxy contains an estimated 100 to 400 billion stars.",
    "A light-year is the distance light travels in one year, approximately 9.46 trillion kilometers.",
    "Enzymes are biological catalysts that speed up chemical reactions in living organisms without being consumed.",
    "The second law of thermodynamics states that entropy (disorder) in a closed system always increases over time.",
    "A transistor is a semiconductor device used to amplify or switch electronic signals; it is the building block of modern computers.",
    "Nuclear fission releases energy by splitting a heavy nucleus (like uranium-235) into smaller fragments.",
    "The ozone layer in the stratosphere absorbs most of the Sun's harmful UV-B and UV-C radiation.",
    "Plate tectonics theory explains that Earth's lithosphere is divided into about 15 major plates that move over time.",
    "pH measures acidity/alkalinity: 7 is neutral, below 7 is acidic, above 7 is alkaline.",
    "Electric current is measured in amperes (A); voltage in volts (V); resistance in ohms (Ω).",
    "The human nervous system has two main parts: the central nervous system (brain + spinal cord) and the peripheral nervous system.",
    "Mitosis is cell division producing two identical daughter cells; meiosis produces four genetically diverse cells (for reproduction).",
    "Black holes are regions of space where gravity is so strong that nothing, not even light, can escape past the event horizon.",
    "The Sun is a G-type main-sequence star located about 26,000 light-years from the center of the Milky Way.",
    "Radioactive decay is the spontaneous transformation of an unstable atomic nucleus, emitting alpha, beta, or gamma radiation.",
    "The Doppler effect is the change in frequency of a wave (sound or light) relative to an observer moving relative to the source.",
]

# ============================================================
# 2. LẬP TRÌNH & COMPUTER SCIENCE
# ============================================================
CS_FACTS = [
    # --- Original 18 ---
    "Python was created by Guido van Rossum and first released in 1991.",
    "Python 3.0 was released on December 3, 2008, and is not backward-compatible with Python 2.",
    "JavaScript was created by Brendan Eich in 1995 while working at Netscape.",
    "The Linux kernel was first released by Linus Torvalds on September 17, 1991.",
    "Git version control system was created by Linus Torvalds in 2005 for Linux kernel development.",
    "SQL (Structured Query Language) was developed by IBM researchers in the early 1970s.",
    "HTTP (HyperText Transfer Protocol) was invented by Tim Berners-Lee at CERN around 1989-1991.",
    "The World Wide Web was invented by Tim Berners-Lee in 1989.",
    "Java was developed by James Gosling at Sun Microsystems and released in 1995.",
    "C programming language was created by Dennis Ritchie at Bell Labs between 1969 and 1973.",
    "Binary search has O(log n) time complexity.",
    "A hash table (hash map) has O(1) average time complexity for insert, lookup, and delete operations.",
    "TCP/IP is the fundamental communication protocol suite of the Internet.",
    "Moore's Law observed that the number of transistors on a microchip doubles approximately every two years.",
    "JSON (JavaScript Object Notation) is a lightweight data interchange format based on JavaScript object syntax.",
    "UTF-8 is a variable-width character encoding that can represent every character in the Unicode standard.",
    "REST (Representational State Transfer) is an architectural style for distributed hypermedia systems.",
    "Docker containers share the host OS kernel, making them more lightweight than virtual machines.",
    # --- New 17 ---
    "Quicksort has an average time complexity of O(n log n) but a worst-case of O(n²).",
    "A linked list is a data structure where each node contains a value and a pointer to the next node.",
    "IPv4 addresses are 32-bit numbers, allowing about 4.3 billion unique addresses.",
    "IPv6 addresses are 128 bits, providing approximately 3.4×10^38 unique addresses.",
    "The OSI model has 7 layers: Physical, Data Link, Network, Transport, Session, Presentation, Application.",
    "NoSQL databases (like MongoDB, Redis, Cassandra) store data in non-relational formats.",
    "HTTPS uses TLS/SSL encryption to secure communication between browser and server.",
    "A stack is LIFO (Last In, First Out); a queue is FIFO (First In, First Out).",
    "Regular expressions (regex) are sequences of characters that define search patterns for string matching.",
    "A compiler translates source code into machine code before execution; an interpreter executes code line by line.",
    "Kubernetes (K8s) is an open-source container orchestration system originally developed by Google.",
    "GraphQL is a query language for APIs developed by Facebook, allowing clients to request exactly the data they need.",
    "WebSocket provides a full-duplex communication channel over a single TCP connection, enabling real-time data exchange.",
    "SSL/TLS certificates use asymmetric encryption (public/private key pairs) to establish secure connections.",
    "SQL injection is a security vulnerability where malicious SQL code is inserted into input fields to manipulate a database.",
    "A virtual machine (VM) emulates a complete computer system, running an OS on top of a hypervisor.",
    "Agile methodology is an iterative software development approach emphasizing collaboration, flexibility, and customer feedback.",
]

# ============================================================
# 3. LỊCH SỬ & ĐỊA LÝ
# ============================================================
HISTORY_FACTS = [
    # --- Original 18 ---
    "Vietnam declared independence on September 2, 1945, when Ho Chi Minh read the Declaration of Independence in Hanoi.",
    "Hanoi (Ha Noi) has been the capital of Vietnam since 1010 when Emperor Ly Thai To moved the capital there.",
    "Ho Chi Minh City (formerly Saigon) is the largest city in Vietnam by population.",
    "The Vietnam War ended on April 30, 1975, with the fall of Saigon.",
    "World War II ended in Europe on May 8, 1945 (V-E Day) and in the Pacific on September 2, 1945 (V-J Day).",
    "World War I began on July 28, 1914, following the assassination of Archduke Franz Ferdinand.",
    "The French Revolution began in 1789 with the storming of the Bastille on July 14.",
    "The United States declared independence on July 4, 1776.",
    "The Berlin Wall fell on November 9, 1989.",
    "The Soviet Union officially dissolved on December 25, 1991.",
    "China has the world's largest population with approximately 1.4 billion people (2024).",
    "India surpassed China as the world's most populous country in 2023.",
    "Russia is the world's largest country by land area, covering about 17.1 million square kilometers.",
    "The Nile River in Africa is considered one of the longest rivers in the world, approximately 6,650 km long.",
    "Mount Everest, at 8,848.86 meters above sea level, is the highest mountain on Earth.",
    "The Pacific Ocean is the largest and deepest ocean, covering about 165 million square kilometers.",
    "Paris is the capital and most populous city of France.",
    "Tokyo is the capital of Japan and one of the most populous metropolitan areas in the world.",
    # --- New 17 ---
    "The Great Wall of China was built over many centuries, with major construction during the Ming Dynasty (1368–1644).",
    "The Renaissance period in Europe roughly spanned from the 14th to the 17th century.",
    "Christopher Columbus reached the Americas in 1492, landing in the Caribbean.",
    "The Industrial Revolution began in Britain in the late 18th century (around 1760–1840).",
    "The Eiffel Tower was completed in 1889 and stands 330 meters tall in Paris, France.",
    "Australia is the world's smallest continent and sixth largest country by land area.",
    "The Amazon River in South America is the world's largest river by discharge volume.",
    "Canada is the second largest country in the world by total area.",
    "The United Nations was founded on October 24, 1945, after World War II.",
    "The Moon is approximately 384,400 km from Earth on average.",
    "Antarctica is the coldest, driest, and windiest continent on Earth.",
    "The Roman Empire officially fell in 476 AD with the abdication of Romulus Augustulus.",
    "The first moon landing was achieved by NASA's Apollo 11 mission on July 20, 1969.",
    "The Cold War was a geopolitical tension between the United States and the Soviet Union from 1947 to 1991.",
    "The Mongol Empire, founded by Genghis Khan in 1206, was the largest contiguous land empire in history.",
    "The printing press was invented by Johannes Gutenberg around 1440, revolutionizing the spread of information.",
    "World War II caused an estimated 70–85 million deaths, making it the deadliest conflict in human history.",
]

# ============================================================
# 4. Y HỌC & SỨC KHỎE
# ============================================================
HEALTH_FACTS = [
    # --- Original 15 ---
    "The normal resting heart rate for adults is between 60 and 100 beats per minute.",
    "Normal blood pressure for adults is approximately 120/80 mmHg (systolic/diastolic).",
    "The human brain weighs approximately 1.3 to 1.4 kilograms (about 3 pounds).",
    "Penicillin was discovered by Alexander Fleming in 1928.",
    "Vaccines work by training the immune system to recognize and combat pathogens.",
    "Type 1 diabetes is an autoimmune disease where the pancreas produces little or no insulin.",
    "Type 2 diabetes is characterized by insulin resistance and relative insulin deficiency.",
    "The human body has approximately 37 trillion cells.",
    "Adults need 7-9 hours of sleep per night according to the American Academy of Sleep Medicine.",
    "COVID-19 is caused by the SARS-CoV-2 coronavirus, first identified in Wuhan, China in late 2019.",
    "The WHO declared COVID-19 a pandemic on March 11, 2020.",
    "Aspirin (acetylsalicylic acid) was developed by Felix Hoffmann at Bayer in 1897.",
    "The four main blood types in the ABO system are A, B, AB, and O.",
    "Vitamin D is synthesized by the human body when skin is exposed to sunlight (UV-B radiation).",
    "Smoking tobacco is the leading cause of preventable death worldwide.",
    # --- New 20 ---
    "The liver is the largest internal organ in the human body and performs over 500 metabolic functions.",
    "There are approximately 5 liters of blood in an average adult human body.",
    "The human lungs have a combined surface area of about 70 square meters.",
    "Insulin is a hormone produced by beta cells in the pancreas that regulates blood glucose levels.",
    "Antibiotic resistance occurs when bacteria evolve to survive exposure to antibiotics, making infections harder to treat.",
    "Body Mass Index (BMI) is calculated as weight (kg) divided by height squared (m²).",
    "The recommended daily water intake for adults is approximately 2–3 liters, varying by activity and climate.",
    "Alzheimer's disease is the most common form of dementia, characterized by progressive memory loss and cognitive decline.",
    "Hypertension is defined as blood pressure consistently above 130/80 mmHg by the American Heart Association (2017 guidelines).",
    "Calcium is the most abundant mineral in the human body, with 99% stored in bones and teeth.",
    "The retina contains two types of photoreceptor cells: rods (light sensitivity) and cones (color vision).",
    "The human digestive system takes approximately 24–72 hours to fully process food from ingestion to excretion.",
    "Cholesterol exists in two main forms: LDL ('bad') which deposits in arteries, and HDL ('good') which removes cholesterol.",
    "The cerebral cortex is the outer layer of the brain responsible for higher functions like thought, language, and consciousness.",
    "Herd immunity is achieved when a sufficient proportion of the population is immune to reduce disease spread.",
    "The appendix is a small, tube-shaped pouch attached to the large intestine with no confirmed essential function in adults.",
    "Vitamin C (ascorbic acid) is essential for collagen synthesis and immune function; deficiency causes scurvy.",
    "The cornea is the transparent front surface of the eye that performs most optical focusing (about 70% of refraction).",
    "MRI (Magnetic Resonance Imaging) uses strong magnetic fields and radio waves to produce detailed images of internal organs.",
    "The polio vaccine was developed by Jonas Salk and announced effective in 1955, largely eradicating the disease.",
]

# ============================================================
# 5. AI / MACHINE LEARNING (liên quan thesis)
# ============================================================
AI_ML_FACTS = [
    # --- Original 25 ---
    "ChatGPT was developed by OpenAI and launched publicly on November 30, 2022.",
    "GPT stands for Generative Pre-trained Transformer.",
    "The Transformer architecture was introduced in the paper 'Attention is All You Need' by Vaswani et al. in 2017.",
    "BERT (Bidirectional Encoder Representations from Transformers) was introduced by Google in 2018.",
    "LoRA (Low-Rank Adaptation) was proposed by Hu et al. from Microsoft in 2021 (paper: 'LoRA: Low-Rank Adaptation of Large Language Models').",
    "Federated Learning was introduced by Google researchers in 2016 to train models across decentralized devices without sharing raw data.",
    "FedAvg (Federated Averaging) is the foundational aggregation algorithm for Federated Learning, proposed by McMahan et al. in 2017.",
    "FedProx extends FedAvg by adding a proximal regularization term to handle heterogeneous networks, proposed by Li et al. at MLSys 2020.",
    "Natural Language Inference (NLI) classifies the relationship between a premise and hypothesis as Entailment, Contradiction, or Neutral.",
    "mDeBERTa-v3 is a multilingual version of DeBERTa (Decoding-enhanced BERT with Disentangled Attention) from Microsoft.",
    "RAG (Retrieval-Augmented Generation) enhances LLM responses by retrieving relevant documents from an external knowledge base.",
    "Hallucination in AI refers to LLMs generating factually incorrect, fabricated, or logically inconsistent content.",
    "NVIDIA FLARE (Federated Learning Application Runtime Environment) is an open-source framework for federated learning.",
    "The ILoRA framework uses QR-based initialization and Concatenated QR Aggregation to handle heterogeneous LoRA ranks in Federated Learning.",
    "Sentence-transformers (SBERT) produces semantically meaningful sentence embeddings suitable for tasks like semantic search.",
    "Cosine similarity measures the cosine of the angle between two vectors and is commonly used for semantic similarity.",
    "PEFT (Parameter-Efficient Fine-Tuning) methods update only a small subset of model parameters, reducing memory and compute requirements.",
    "Confidential Computing uses hardware-based trusted execution environments (TEEs) to protect data in use.",
    "Intel TDX and AMD SEV are hardware technologies that enable Confidential Computing by encrypting data in memory.",
    "In Federated Learning, only model updates (gradients or weights) — not raw data — are shared with the central server.",
    "Non-IID (non-Independent and Identically Distributed) data is a major challenge in Federated Learning, as different clients may have very different data distributions.",
    "Knowledge distillation transfers knowledge from a larger teacher model to a smaller student model.",
    "Quantization reduces model size by representing weights with lower precision (e.g., INT8 instead of FP32).",
    "Differential privacy adds calibrated noise to model updates to provide mathematical privacy guarantees in Federated Learning.",
    "The MIRAGE benchmark dataset is used to evaluate medical RAG systems, as used in the C-FedRAG paper.",
    # --- New 15 ---
    "The attention mechanism computes a weighted sum of value vectors, with weights determined by query–key dot products.",
    "Gradient descent is an optimization algorithm that iteratively updates parameters in the direction of the negative gradient to minimize loss.",
    "Overfitting occurs when a model performs well on training data but poorly on unseen data due to memorizing noise.",
    "L2 regularization (Ridge) adds the squared sum of weights to the loss function to penalize large weights and reduce overfitting.",
    "Batch normalization normalizes layer activations across a mini-batch to stabilize and accelerate training.",
    "Cross-entropy loss is commonly used for classification; it measures divergence between predicted probability distribution and true labels.",
    "The F1 score is the harmonic mean of precision and recall: 2 × (precision × recall) / (precision + recall).",
    "Transfer learning reuses a model pretrained on one task as the starting point for a model on a different, related task.",
    "Word2Vec is a neural technique producing word embeddings that capture semantic relationships between words.",
    "The ROC curve plots true positive rate vs. false positive rate; AUC (area under curve) measures overall classification performance.",
    "GPT-4 was released by OpenAI in March 2023 and introduced multimodal capabilities (text + image input).",
    "Claude is a family of AI assistants developed by Anthropic, designed with a focus on safety and helpfulness.",
    "Gemini is Google DeepMind's multimodal AI model family, released in December 2023.",
    "LLaMA (Large Language Model Meta AI) is an open-weights LLM family released by Meta, enabling academic and commercial research.",
    "Prompt engineering is the practice of crafting inputs to LLMs to elicit desired outputs without changing model weights.",
]

# ============================================================
# 6. KINH TẾ & DOANH NGHIỆP
# ============================================================
BUSINESS_FACTS = [
    # --- Original 10 ---
    "Apple Inc. was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne on April 1, 1976.",
    "Amazon was founded by Jeff Bezos in 1994, initially as an online bookstore.",
    "Google was founded by Larry Page and Sergey Brin in 1998 while they were PhD students at Stanford.",
    "Microsoft was founded by Bill Gates and Paul Allen on April 4, 1975.",
    "Meta (formerly Facebook) was founded by Mark Zuckerberg in 2004.",
    "OpenAI was founded in December 2015 by Elon Musk, Sam Altman, Greg Brockman, and others.",
    "NVIDIA was founded in 1993 by Jensen Huang, Chris Malachowsky, and Curtis Priem.",
    "The GDP (Gross Domestic Product) measures the total value of goods and services produced in a country.",
    "Inflation refers to the general increase in prices and decrease in purchasing power of money over time.",
    "The World Bank and International Monetary Fund (IMF) were both established in 1944 at the Bretton Woods Conference.",
    # --- New 20 ---
    "Elon Musk co-founded Tesla Motors in 2003 and became CEO in 2008.",
    "Elon Musk founded SpaceX in 2002 with the goal of reducing space travel costs and eventually colonizing Mars.",
    "Alibaba Group was founded by Jack Ma in Hangzhou, China, in 1999 as a B2B marketplace.",
    "Samsung Electronics was established in 1969 and is headquartered in Suwon, South Korea.",
    "Toyota Motor Corporation was founded in 1937 and is headquartered in Toyota, Aichi, Japan.",
    "Bitcoin was created by Satoshi Nakamoto (a pseudonym) and launched in January 2009.",
    "Blockchain is a distributed ledger technology where data is stored in cryptographically linked blocks.",
    "The European Union was formally established by the Maastricht Treaty, which entered into force on November 1, 1993.",
    "The World Trade Organization (WTO) was established on January 1, 1995, succeeding GATT.",
    "Venture capital (VC) firms invest in early-stage startups in exchange for equity.",
    "An Initial Public Offering (IPO) is when a private company offers shares to the public for the first time.",
    "The S&P 500 tracks the performance of 500 large companies listed on US stock exchanges.",
    "NASDAQ is a US stock exchange known for listing many technology and growth companies.",
    "The Federal Reserve (the Fed) is the central banking system of the United States, established in 1913.",
    "Interest rates set by central banks influence borrowing costs, inflation, and overall economic activity.",
    "Market capitalization is calculated as share price × total number of outstanding shares.",
    "Net Present Value (NPV) is the difference between the present value of cash inflows and outflows over time.",
    "The GINI coefficient measures income inequality within a nation, ranging from 0 (perfect equality) to 1 (maximum inequality).",
    "Supply and demand is the fundamental economic principle: price rises when demand exceeds supply, and falls when supply exceeds demand.",
    "Warren Buffett is the CEO of Berkshire Hathaway and is widely regarded as the most successful long-term investor in history.",
]

# ============================================================
# 7. VIỆT NAM (domain mới)
# ============================================================
VIETNAM_FACTS = [
    "Vietnam has a total area of approximately 331,212 square kilometers.",
    "Vietnam has a population of approximately 97 million people (2024 estimate), ranking 15th most populous globally.",
    "Vietnam is divided into 63 provinces and municipalities (tỉnh và thành phố trực thuộc Trung ương).",
    "The Mekong River Delta (Đồng bằng sông Cửu Long) is Vietnam's most important agricultural region, producing roughly half the country's rice.",
    "Vietnam's official currency is the Vietnamese Dong (VND).",
    "Vietnamese (Tiếng Việt) is the official and national language of Vietnam.",
    "Vietnam uses a Latin-based alphabet (Quốc ngữ) with diacritical marks, developed by Catholic missionaries in the 17th century.",
    "The Socialist Republic of Vietnam was officially established on July 2, 1976, after the reunification of North and South Vietnam.",
    "Vietnam joined the Association of Southeast Asian Nations (ASEAN) on July 28, 1995.",
    "Vietnam joined the World Trade Organization (WTO) on January 11, 2007.",
    "Ha Long Bay, with over 1,600 islands and islets in the Gulf of Tonkin, was designated a UNESCO World Heritage Site in 1994.",
    "Hoi An Ancient Town was recognized as a UNESCO World Heritage Site in 1999.",
    "My Son Sanctuary, a group of ancient Cham Hindu temples in Quảng Nam province, is a UNESCO World Heritage Site.",
    "The Hue Monuments Complex was Vietnam's first UNESCO World Heritage Site, designated in 1993.",
    "Vietnam's GDP is approximately $430 billion USD (2023), making it one of Southeast Asia's fastest-growing economies.",
    "Vietnam's main export products include electronics (largest), garments, footwear, machinery, and seafood.",
    "Samsung Electronics manufactures a significant portion of its global smartphones in factories in Thai Nguyen and Bac Ninh, Vietnam.",
    "Phở is a traditional Vietnamese noodle soup consisting of broth, rice noodles (bánh phở), herbs, and meat, originating in Northern Vietnam.",
    "Bánh mì is a Vietnamese sandwich served in a French baguette, reflecting French colonial culinary heritage.",
    "Vietnam is the world's second-largest exporter of coffee (after Brazil), primarily Robusta beans.",
    "Vietnam is the world's largest producer and exporter of cashew nuts, accounting for about 30% of global supply.",
    "The Ao Dai is Vietnam's traditional national garment, a long dress worn over trousers.",
    "Tết Nguyên Đán (Vietnamese Lunar New Year) is the most important traditional festival, typically in late January or February.",
    "Vietnam has a one-party socialist republic system governed by the Communist Party of Vietnam.",
    "Vingroup is Vietnam's largest private conglomerate, with major subsidiaries including VinFast (EVs), Vinhomes (real estate), and Vinpearl.",
    "VinFast, Vietnam's first domestic car manufacturer, listed on the NASDAQ stock exchange in August 2023.",
    "The Ho Chi Minh City Metro Line 1 (Ben Thanh – Suoi Tien) opened for commercial operation in December 2024.",
    "Vietnam's Doi Moi (renovation) economic reform, launched in 1986, transitioned the country from a centrally planned to a market-oriented economy.",
    "Vietnam has a coastline of approximately 3,260 km (excluding islands), making it one of the longer coastlines in Southeast Asia.",
    "The Red River Delta (Đồng bằng sông Hồng) in northern Vietnam is one of the most densely populated regions in the world.",
    "Vietnam hosts approximately 16–18 million international tourists per year (pre-COVID peak, 2019).",
    "Nha Trang, Da Nang, and Phu Quoc are Vietnam's most popular coastal tourist destinations.",
    "The Truong Son mountain range (Annamite Range) runs approximately 1,100 km along the Vietnam–Laos–Cambodia border.",
    "Vietnam shares land borders with China to the north, Laos to the northwest, and Cambodia to the southwest.",
    "The Vietnamese dong (VND) is not freely convertible internationally; the State Bank of Vietnam manages the exchange rate.",
    "Vietnam's National University system (Đại học Quốc gia) has two main campuses: VNU-Hanoi and VNU-Ho Chi Minh City.",
    "Vietnam requires 12 years of mandatory schooling, culminating in the National High School Graduation Examination (THPT).",
    "The Independence Palace (Dinh Độc Lập) in Ho Chi Minh City was the seat of the South Vietnamese government until April 30, 1975.",
    "Hanoi's Hoan Kiem Lake (Hồ Hoàn Kiếm) is a central landmark associated with the legend of the restored sword of King Le Loi.",
    "Vietnamese cuisine is known for its balance of flavors using fresh herbs, fish sauce (nước mắm), and minimal use of oil.",
]

# ============================================================
# 8. TOÁN HỌC & LOGIC (domain mới)
# ============================================================
MATH_FACTS = [
    "The Pythagorean theorem states: in a right triangle, a² + b² = c², where c is the hypotenuse.",
    "Pi (π) is the ratio of a circle's circumference to its diameter, approximately 3.14159265358979.",
    "Euler's identity is e^(iπ) + 1 = 0, combining five fundamental mathematical constants.",
    "The number e (Euler's number) is approximately 2.71828 and is the base of natural logarithms.",
    "A prime number has exactly two divisors: 1 and itself. The first five primes are 2, 3, 5, 7, 11.",
    "The Fibonacci sequence starts 0, 1, 1, 2, 3, 5, 8, 13... where each term is the sum of the two preceding terms.",
    "A logarithm log_b(x) is the exponent to which base b must be raised to produce x: log_2(8) = 3.",
    "The derivative of a function measures its instantaneous rate of change; the integral measures accumulated area under a curve.",
    "A matrix is a rectangular array of numbers; matrix multiplication is not commutative (AB ≠ BA in general).",
    "Bayes' theorem: P(A|B) = P(B|A) × P(A) / P(B), relating conditional probabilities.",
    "The normal (Gaussian) distribution is a bell-shaped probability distribution defined by its mean (μ) and standard deviation (σ).",
    "Standard deviation measures how spread out values are from the mean; variance is the square of standard deviation.",
    "A vector space is a set of vectors that can be added together and multiplied by scalars, satisfying 8 axioms.",
    "Boolean algebra uses AND, OR, NOT operations on true/false values; it forms the mathematical foundation of digital circuits.",
    "Big-O notation describes the upper bound of an algorithm's time or space complexity as input size grows.",
    "The Euclidean distance between two points (x1,y1) and (x2,y2) is sqrt((x2-x1)² + (y2-y1)²).",
    "Dot product of two vectors a·b = |a||b|cos(θ), where θ is the angle between them.",
    "A function is bijective (one-to-one and onto) if every element of the codomain has exactly one preimage.",
    "Modular arithmetic (clock arithmetic): a ≡ b (mod n) means a and b have the same remainder when divided by n.",
    "The quadratic formula solves ax² + bx + c = 0: x = (−b ± √(b²−4ac)) / (2a).",
    "Gradient of a scalar field is a vector pointing in the direction of steepest ascent.",
    "Eigenvalues and eigenvectors satisfy Av = λv; they describe how a linear transformation scales specific directions.",
    "The Central Limit Theorem states that the sum of many independent random variables tends toward a normal distribution.",
    "Set theory: the union A∪B contains all elements in A or B; intersection A∩B contains elements in both A and B.",
    "Combinatorics: the number of ways to choose k items from n without replacement is C(n,k) = n! / (k!(n-k)!).",
]

# ============================================================
# MAIN
# ============================================================

ALL_DOMAINS = [
    ("science_tech",       SCIENCE_FACTS),
    ("cs_programming",     CS_FACTS),
    ("history_geography",  HISTORY_FACTS),
    ("health_medicine",    HEALTH_FACTS),
    ("ai_ml_federated",    AI_ML_FACTS),
    ("business_economy",   BUSINESS_FACTS),
    ("vietnam_context",    VIETNAM_FACTS),
    ("math_logic",         MATH_FACTS),
]

TOTAL_EXPECTED = sum(len(f) for _, f in ALL_DOMAINS)


def seed_all():
    print("=" * 60)
    print("C-FedRAG Seed Data Loader")
    print(f"Total facts to load: {TOTAL_EXPECTED} across {len(ALL_DOMAINS)} domains")
    print("=" * 60)

    # Check server alive
    try:
        r = requests.get(f"{LOCAL_API}/health", timeout=3)
        print(f"Server: {r.json()}")
    except Exception:
        print(f"ERROR: Cannot connect to {LOCAL_API}.")
        print("Please start local_agent.py first:")
        print("  cd 2_Local_Edge_Node && python local_agent.py")
        return

    total_added = 0
    for domain, facts in ALL_DOMAINS:
        print(f"\nLoading domain: [{domain}] ({len(facts)} facts)...")
        ok = 0
        for fact in facts:
            try:
                r = requests.post(f"{LOCAL_API}/add-fact",
                                  json={"fact_text": fact, "source": domain},
                                  timeout=5)
                if r.json().get("status") == "success":
                    ok += 1
            except Exception as e:
                print(f"  ERROR: {e}")
        print(f"  Added {ok}/{len(facts)} facts.")
        total_added += ok

    print(f"\n{'='*60}")
    print(f"Done! Total facts loaded: {total_added}/{TOTAL_EXPECTED}")

    # Final stats
    try:
        r = requests.get(f"{LOCAL_API}/stats", timeout=3)
        s = r.json()
        print(f"RAG knowledge base: {s['total_facts_in_rag']} facts total")
    except Exception:
        pass
    print("=" * 60)
    print("System is ready for your friend group!")
    print("=" * 60)


if __name__ == "__main__":
    seed_all()
