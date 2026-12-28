<div align="center">

# AI Resume Analyzer

**Skill-based job role matching using TF-IDF and cosine similarity**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

[**Live Application**](https://resume-analyzer-o56tsrzgbucfonadwrycpz.streamlit.app/)

<img src="resume-preview.png" alt="AI Resume Analyzer showing detected skills, top role matches and skill gaps" width="800">

</div>

---

## Overview

AI Resume Analyzer is a web application that reads a resume, identifies technical skills and compares them with the requirements of 15 job roles. It shows the closest matches and the skills still missing for a chosen role.

## Features

| Feature | Description |
|---|---|
| Resume input | Upload a text-based PDF or type your skills |
| Skill detection | Recognises listed skills and common alternative spellings |
| Role matching | Ranks roles and highlights the top three |
| Skill gap analysis | Compares your skills with a target role |
| Role comparison | Interactive chart of the leading matches |
| Report export | Downloads the results as a CSV file |

## How it works

```mermaid
flowchart LR
    A[PDF or text] --> B[Extract skills]
    B --> C[TF-IDF vectors]
    D[(jobs.csv)] --> C
    C --> E[Cosine similarity]
    E --> F[Ranked roles and skill gaps]
```

1. Text is extracted from the resume.
2. Known skills and their aliases are detected.
3. The detected skills and each role's skills are converted into TF-IDF vectors.
4. Roles are ranked by cosine similarity.

## Getting started

```bash
git clone https://github.com/Ojas4git/resume-analyzer.git
cd resume-analyzer
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```text
resume-analyzer/
├── .streamlit/
│   └── config.toml        # Theme
├── app.py                 # Streamlit application
├── jobs.csv               # Roles and required skills
├── requirements.txt       # Dependencies
├── resume_analyzer.ipynb  # Notebook
├── resume-preview.png     # Screenshot
└── README.md
```

## Customising roles

Each row in `jobs.csv` holds a role name and its skills, separated by semicolons:

```csv
role,skills
Data Analyst,excel;sql;data visualization;power bi;statistics;python;tableau
```

## Limitations

- Only skills listed in the application are detected.
- Scores measure skill overlap. They are not an ATS score or a hiring prediction.
- Scanned or image-only PDFs are not supported.
- The role definitions are manually written examples.

## Roadmap

- [ ] Match against a pasted job description
- [ ] Semantic matching with sentence embeddings
- [ ] OCR for scanned resumes
- [ ] Evaluation on a labelled set of resumes

## Author

**Ojas Savkar**, Mechanical Engineering student
[GitHub](https://github.com/Ojas4git)
