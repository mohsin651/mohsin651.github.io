// All your research papers - just add new entries to add papers
export type Paper = {
  title: string;
  authors: string;
  venue?: string;
  year: number;
  status?: "Published" | "Industrial White Paper" | "Preprint" | "Submitted" | "Under Review" | "Accepted" | "Accepted, Non-Archival" | "In Progress";
  link?: string;
  pdf?: string;
  abstract?: string;
  selected?: boolean; // show on homepage
  nonArchival?: boolean; // explicitly place in the non-archival section, even with a PDF
};

export const papers: Paper[] = [
  {
    title: "Cross-Camera Re-Identification on Urban Elements 2026: A Two-Seed Ensemble with Camera-Adversarial Refinement",
    authors: "Mohsin Imam, Shihab Muhtasim",
    venue: "Urban Elements ReID Challenge 2026 — Team SkyNet technical report (non-archival)",
    year: 2026,
    nonArchival: true,
    pdf: "/pdf/urban-elements-reid-challenge-report-revised.pdf",
  },
  {
    title: "Hybrid AI for Intelligent Video and VSaaS: Bringing Vision-Language Model Analytics to the Edge",
    authors: "Pubudu Silva, David Raske, Basak Caprak Senzeybek, Jorge Abrines, Ana Pérez, Mohsin Imam, Biswarup Mukherjee",
    venue: "Intel Corporation & Vaelsys",
    year: 2026,
    status: "Industrial White Paper",
    link: "https://www.intel.com/content/www/us/en/content-details/931786/hybrid-ai-for-intelligent-video.html",
    pdf: "https://cdrdv2.intel.com/v1/dl/getContent/931786?fileName=931786_Hybrid_AI_for_Intelligent_Video_and_VSaaS_Whitepaper_Rev1.0.pdf",
    selected: true,
  },
  {
    title: "DAMM: Dynamic Modality Aware Weighted Embeddings Fusion for Multimodal Meme Detection",
    authors: "Mohsin Imam, Utathya Aich, Ram Sarkar",
    venue: "Knowledge-Based Systems, Elsevier",
    year: 2026,
    status: "Published",
    link: "https://doi.org/10.1016/j.knosys.2026.116126",
    selected: true,
  },
  {
    title: "SkyAdapt: Physics-Grounded Color Modeling for Source-Free Drone Detection Under Varying Illumination",
    authors: "Mohsin Imam",
    venue: "V3SC Workshop, ICPR",
    year: 2026,
    status: "Accepted, Non-Archival",
    link: "/pdf/skyadapt-mohsin-imam.pdf",
    pdf: "/pdf/skyadapt-mohsin-imam.pdf",
    selected: true,
  },
  {
    title: "Pulse Rate Variability During Self-Selected Music Listening: An Exploratory Pilot Study",
    authors: "Mohsin Imam, Sofia Acosta, Gourab Roy, Márton Áron Goda, Janka Hatvani",
    venue: "IEEE Signal Processing in Medicine and Biology Symposium (SPMB)",
    year: 2026,
    status: "Accepted",
    link: "https://isip.piconepress.com/conferences/ieee_spmb/2026/papers/09_spmb_p01_03.pdf",
    pdf: "https://isip.piconepress.com/conferences/ieee_spmb/2026/papers/09_spmb_p01_03.pdf",
  },
  {
    title: "On Utilizing Deep Learning Models for Preventing Harmful Response in LLMs",
    authors: "Mohsin Imam, Salehah Hamzah, Shalini Aggarwal, Soumyabrata Dev, V.B Surya Prasath",
    venue: "Neural Networks, Elsevier",
    year: 2024,
    status: "Under Review",
    selected: true,
    abstract: "Past few years have witnessed tremendous progress in artificial intelligence (AI) technologies including but not limited to natural language processing (NLP), metaverse, and generative models. To enhance the security of LLMs and prevent them from responding to adversarial prompts, we utilize machine learning, deep learning and transformer models as external prompt classifiers. Our proposed ensemble of the BERT-DistilBERT model achieved 97.56% accuracy in identifying malicious/adversarial prompts.",
  },
  {
    title: "Air Quality Monitoring Using Statistical Learning Models for Sustainable Environment",
    authors: "Mohsin Imam, Sufiyan Adam, Soumyabrata Dev, Nashreen Nesa",
    venue: "Intelligent Systems with Applications, Elsevier",
    year: 2024,
    status: "Published",
    link: "https://doi.org/10.1016/j.iswa.2024.200333",
    selected: true,
  },
  {
    title: "Do Vision–Language Models Trust Incorrect Anomaly Regions? A Counterfactual Reliability Study for Industrial Inspection",
    authors: "Mohsin Imam, Aymen Bennabi, Eduardo Cermeño",
    venue: "ACM AI Letters",
    year: 2026,
    status: "Submitted",
    link: "/pdf/vlm-anomaly-counterfactual-reliability.pdf",
    pdf: "/pdf/vlm-anomaly-counterfactual-reliability.pdf",
    selected: true,
  },
  {
    title: "An Ensemble Method for Categorizing Cardiovascular Disease",
    authors: "Mohsin Imam, Sufiyan Adam, Neetu Agrawal, Suyash Kumar, Anjana Gosain",
    venue: "International Conference on Advances in IoT and Security with AI",
    year: 2023,
    status: "Published",
    link: "https://doi.org/10.1007/978-981-99-5088-1_24",
  },
  {
    title: "Study of Student Personality Trait on Spear-Phishing Susceptibility Behavior",
    authors: "Mohamad Alhaddad, Masnizah Mohd, Faizan Qamar, Mohsin Imam",
    venue: "International Journal of Advanced Computer Science and Applications (IJACSA), 14(5)",
    year: 2023,
    status: "Published",
    link: "https://doi.org/10.14569/IJACSA.2023.0140571",
    pdf: "https://thesai.org/Downloads/Volume14No5/Paper_71-Study_of_Student_Personality_Trait_on_Spear_Phishing.pdf",
  },
  {
    title: "A Review of Applications and Security: Blockchain Technology",
    authors: "Mohsin Imam, Kavita Saini",
    venue: "Book Chapter: Blockchain and EHR, Nova Science Publisher",
    year: 2024,
    status: "Published",
    link: "https://novapublishers.com/shop/blockchain-and-ehr/",
  },
  {
    title: "Cyber Threat Analysis and Mitigation in Emerging Information Technology (IT) Trends",
    authors: "Mohsin Imam, Mohd Anas Wajid, Bharat Bhushan, Alaa Ali Hameed, Akhtar Jamil",
    venue: "Emerging Trends and Applications in Artificial Intelligence, ICETAI 2023, Springer",
    year: 2024,
    status: "Published",
    link: "https://doi.org/10.1007/978-3-031-56728-5_47",
  },
  {
    title: "Comparative Analysis of Deep Learning Models for Alzheimer's Disease Stage Classification Using Transfer Learning",
    authors: "Archana Gahlaut, Mohsin Imam",
    venue: "IEEE ICCCIS",
    year: 2023,
    status: "Published",
    link: "https://ieeexplore.ieee.org/document/10425684",
  },
  {
    title: "Precision Location Keyword Detection Using Offline Speech Recognition Technique",
    authors: "Mohsin Imam, Gaurav Gupta",
    venue: "Preprints.org",
    year: 2023,
    status: "Preprint",
    link: "https://doi.org/10.20944/preprints202310.0690.v2",
    pdf: "https://www.preprints.org/manuscript/202310.0690/v2/download",
  },
  {
    title: "Parametric Optimization and Comparative Study of Machine Learning and Deep Learning Algorithms for Breast Cancer Diagnosis",
    authors: "Parul Jain, Shalini Aggarwal, Sufiyan Adam, Mohsin Imam",
    venue: "Breast Disease, IOS Press",
    year: 2024,
    status: "Published",
    link: "https://doi.org/10.3233/BD-240018",
  },
  {
    title: "Assessing AI Chatbot Responses in Promoting COVID-19 Vaccine Acceptance",
    authors: "Abdul Aahad Qureshi, Mohsin Imam",
    venue: "Social Science Research Network",
    year: 2024,
    status: "Preprint",
    link: "https://doi.org/10.2139/ssrn.4851422",
  },
  {
    title: "Adversarial Learning for Enhancing Security in Cobot-Driven Industries: A Machine Learning Approach to Risk Mitigation",
    authors: "Mohsin Imam, Mohd Anas Wajid, Claudia Camacho-Zuñiga, Mohammad Saif Wajid, Shalini Aggarwal",
    venue: "Book chapter: Intersection of Machine Learning and Computational Social Sciences, CRC Press",
    year: 2026,
    status: "Published",
    link: "https://doi.org/10.1201/9781003766902-11",
  },
  {
    title: "Applications of Multimodal Deep Learning in Medicine",
    authors: "Pankaj Rajdeo, ..., Mohsin Imam, VB Surya Prasath",
    venue: "Springer Handbook on Medical Biotechnology",
    year: 2024,
    status: "Under Review",
  },
  {
    title: "Enhancing BERT-Based Models for Detecting Race, Violence, and Hate Speech in Low-Resource Settings",
    authors: "Salehah Hamzah, Mohsin Imam, Masnizah Mohammad",
    year: 2024,
    status: "Under Review",
  },
  {
    title: "Building Blockchain-powered Decentralized Applications with Solidity: A Project-Oriented Guide",
    authors: "Sparsh Sharma, Mohsin Imam",
    year: 2024,
    status: "In Progress",
  },
];
