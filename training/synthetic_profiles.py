#!/usr/bin/env python3
"""Deterministic generator of 25 fictional early-career / student rubrics.

Output: ``profiles.jsonl``, one object per line:
    {"profile_id": "syn-07", "metadata": {...structured gates...}, "rubric_markdown": "..."}

The markdown mirrors local_runner/CANDIDATE_RUBRIC.example.md (Candidate Snapshot,
Career Tracks with career ranges, Score Anchors, Known Gaps) plus two sections the
distillation needs: explicit Dual-Meter Guidance (what drives interest_iem vs
requirements_match) and Hard Gates (location / language / schedule).

Profiles are entirely fictional: no names, contact data or real CV content. Ids
are ``syn-01`` ... ``syn-25``. The seed only varies phrasing/ordering, so the
same --seed always yields byte-identical output.

Usage (CPU, no GPU needed; run anywhere, including the Verda box):

    uv run python training/synthetic_profiles.py --out data/training/profiles.jsonl --seed 7
    # on the Verda instance (after `pip install -r training/requirements-gpu.txt` is NOT needed):
    python training/synthetic_profiles.py --out /workspace/run1/profiles.jsonl --seed 7 --count 25
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SUMMER = "Summer 2027"


def _sched(summer_only=False, pt=None, ft_from=None, no_shift=True):
    return {"summer_only": summer_only, "max_parttime_hours_semester": pt,
            "fulltime_from": ft_from, "no_shift_work": no_shift}


# fam, degree, year_label, cities, remote, languages, sv_policy, sched, wide,
# strengths, tech_gaps, other_gaps, tracks [(name, lo, hi, text)], low_fit, iem_drivers, req_drivers
SPECS: list[dict] = [
    dict(fam="iem", degree="Industrial Engineering & Management B.Sc.", year="1st-year",
         cities=["Tampere", "Helsinki"], remote="hybrid ok; fully remote only within Finland",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(summer_only=True, pt=20),
         strengths=["quantitative problem solving", "Excel and financial key figures", "Python scripting", "student-association leadership"],
         tech=["no SQL or BI tooling", "no ERP exposure"], gaps=["only first-year coursework", "no prior internship"],
         tracks=[("Strategy & Corporate Development", 80, 100, "corporate strategy, market analysis, business cases"),
                 ("Industrial Analytics & Operations", 65, 85, "process improvement, cost analytics, project coordination"),
                 ("Startup Business Analyst", 60, 80, "growth/GTM analysis at early-stage firms")],
         low_fit="door-to-door sales, pure recruiting, manual factory floor work",
         iem="strategy, analytics-driven business roles with visible ownership", req="1st-year stage, Excel/Python level, no internship history"),
    dict(fam="iem", degree="Industrial Engineering & Management B.Sc.", year="3rd-year",
         cities=["Espoo", "Helsinki", "Vantaa"], remote="hybrid ok",
         langs=dict(fi="native", en="fluent", sv="working"), sv_ok=True,
         sched=_sched(ft_from="2027-06-01"),
         strengths=["supply and demand modelling", "SQL and Power BI dashboards", "bilingual FI/SV communication", "thesis on logistics KPIs"],
         tech=["limited cloud/data-engineering experience"], gaps=["wants thesis-compatible roles", "no consulting exposure"],
         tracks=[("Business Analyst / Operations Excellence", 80, 100, "KPI design, lean, process analytics"),
                 ("Procurement & Supply Chain Analytics", 70, 90, "spend analysis, supplier performance"),
                 ("Corporate Finance Trainee", 60, 80, "controlling, forecasting")],
         low_fit="pure software engineering, retail floor roles, unpaid internships",
         iem="analytics-heavy IEM roles at industrial or energy companies", req="3rd-year B.Sc. skills incl. SQL/BI; thesis time limits"),
    dict(fam="iem", degree="Industrial Engineering & Management M.Sc.", year="1st-year M.Sc.",
         cities=["Oulu", "Helsinki"], remote="remote ok within Finland",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(pt=20),
         strengths=["technology management coursework", "R and Python for analysis", "project management basics", "hackathon winner"],
         tech=["no production ML", "no ERP"], gaps=["needs flexible hours around lectures", "no full-time permanent interest yet"],
         tracks=[("Technology Strategy & Product Management", 80, 100, "product analyst, tech scouting, roadmap analysis"),
                 ("Innovation & New Business Development", 70, 90, "commercialisation of deep-tech"),
                 ("Industrial Project Coordination", 55, 75, "PMO assistant roles")],
         low_fit="shift-based production work, sales quota roles",
         iem="technology-business hybrids, deep-tech commercialisation", req="part-time availability only; M.Sc. 1st year"),
    dict(fam="finance_pe", degree="Economics B.Sc.", year="2nd-year",
         cities=["Helsinki"], remote="on-site or hybrid in Helsinki only",
         langs=dict(fi="native", en="fluent", sv="basic"), sv_ok=False,
         sched=_sched(summer_only=True),
         strengths=["financial statement analysis", "Excel modelling", "stock-pitch club", "strong math background"],
         tech=["no VBA", "no Bloomberg/FactSet"], gaps=["only two years of study", "no finance internship yet"],
         tracks=[("Investment Banking / M&A Analyst Intern", 85, 100, "deal support, valuation, pitch decks"),
                 ("Corporate Finance & Treasury", 70, 90, "FP&A, treasury analytics"),
                 ("Asset Management Intern", 70, 90, "portfolio analytics, equity research")],
         low_fit="insurance sales, call-centre roles, bookkeeping-only",
         iem="deals, investing and markets", req="2nd-year stage; modelling skills but no tool licences/experience"),
    dict(fam="finance_pe", degree="Finance M.Sc. (international programme)", year="2nd-year M.Sc.",
         cities=["Helsinki", "Espoo"], remote="hybrid ok",
         langs=dict(fi="none", en="fluent", sv="none"), sv_ok=False, en_only=True,
         sched=_sched(ft_from="2027-01-15"),
         strengths=["LBO and DCF modelling", "venture-capital case competitions", "multilingual background", "prior analyst internship abroad"],
         tech=["no Python", "light SQL"], gaps=["no Finnish; Finnish-required roles are not feasible", "visa timing for non-EU roles"],
         tracks=[("Private Equity / Venture Capital Associate Intern", 85, 100, "deal sourcing, due diligence, portfolio monitoring"),
                 ("M&A / Transaction Advisory", 80, 95, "valuation and deal execution support"),
                 ("Corporate Development", 65, 85, "inorganic growth analysis")],
         low_fit="roles requiring Finnish, retail banking sales",
         iem="PE/VC, M&A, investing", req="final-year M.Sc. level; English-only working environment"),
    dict(fam="wide_open", degree="Business Administration B.Sc.", year="2nd-year",
         cities=["Helsinki", "Espoo", "Vantaa"], remote="hybrid or remote ok",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(summer_only=True, pt=15),
         strengths=["generalist analytical thinking", "presentation skills", "Excel", "volunteer organiser"],
         tech=["no coding"], gaps=["undecided about specialisation"],
         tracks=[("Anything analytical or commercial", 60, 90, "business analyst, sales operations, marketing analytics, finance, strategy, operations"),
                 ("Trainee programmes at large employers", 65, 85, "rotational trainee schemes"),
                 ("Startup generalist", 55, 80, "ops, growth, partnerships")],
         low_fit="pure manual labour and hard-quota B2C door sales",
         iem="almost any business-facing role is fine", req="2nd-year stage, no coding"),
    dict(fam="consulting", degree="Industrial Engineering & Management M.Sc.", year="1st-year M.Sc.",
         cities=["Helsinki"], remote="on-site in Helsinki preferred",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(ft_from="2027-08-01"),
         strengths=["structured problem solving", "case-interview preparation", "slide building", "consulting club board member"],
         tech=["basic SQL only", "no Alteryx/Tableau"], gaps=["no consulting internship yet", "available full-time only from August 2027"],
         tracks=[("Management & Strategy Consulting", 85, 100, "business analyst intern, strategy case work"),
                 ("Big-4 Advisory / Deals", 70, 90, "transaction services, risk advisory"),
                 ("In-house Strategy & Transformation", 65, 85, "internal consulting teams")],
         low_fit="IT support, pure sales, recruiting",
         iem="classic strategy consulting", req="available only from Aug 2027; M.Sc. 1st-year"),
    dict(fam="consulting", degree="Business & Technology B.Sc.", year="3rd-year",
         cities=["Helsinki", "Espoo", "Turku"], remote="hybrid ok",
         langs=dict(fi="native", en="fluent", sv="fluent"), sv_ok=True,
         sched=_sched(summer_only=True, pt=20),
         strengths=["digital transformation coursework", "Swedish/Finnish/English fluency", "stakeholder workshops", "data visualisation"],
         tech=["no cloud certification"], gaps=["wants B.Sc. thesis time protected", "no prior consulting exposure"],
         tracks=[("Technology & Digital Consulting", 80, 100, "digital strategy, IT advisory, analytics consulting"),
                 ("Public-sector & Nordic Advisory", 70, 90, "Swedish-speaking client work welcome"),
                 ("Business Analyst, SaaS", 60, 80, "customer success analytics")],
         low_fit="door sales, manual warehouse work, shift work",
         iem="digital/tech consulting", req="B.Sc. 3rd year; summer or <=20h/week"),
    dict(fam="cs_ai", degree="Computer Science M.Sc. (AI track)", year="1st-year M.Sc.",
         cities=["Espoo", "Helsinki"], remote="remote ok within EU",
         langs=dict(fi="none", en="fluent", sv="none"), sv_ok=False, en_only=True,
         sched=_sched(pt=20),
         strengths=["PyTorch and transformers fine-tuning", "ML research assistantship", "strong Python/C++", "open-source contributions"],
         tech=["limited MLOps/Kubernetes", "no Rust"], gaps=["English-only; Finnish-required roles not feasible", "study load limits to 20h/week"],
         tracks=[("Applied ML / AI Engineer Intern", 85, 100, "LLM applications, fine-tuning, evaluation"),
                 ("Data Science / Research Intern", 75, 95, "modelling, experimentation"),
                 ("AI Product / Solutions Engineering", 60, 80, "customer-facing AI prototypes")],
         low_fit="non-technical sales, support desks, hardware-only roles",
         iem="LLM/AI products and research-adjacent roles", req="needs strong ML + Python; 20h/week cap"),
    dict(fam="cs_ai", degree="Computer Science B.Sc.", year="2nd-year",
         cities=["Tampere", "Helsinki"], remote="remote ok within Finland",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(summer_only=True),
         strengths=["Python and JavaScript projects", "game-jam experience", "Git and basic CI", "curiosity about ML"],
         tech=["no deep learning experience", "no cloud deployment"], gaps=["only second-year", "no prior software internship"],
         tracks=[("Software Engineering Summer Trainee", 80, 100, "backend/full-stack summer jobs"),
                 ("Data / Analytics Junior", 65, 85, "BI, data wrangling"),
                 ("AI Prototyping Intern", 65, 90, "LLM tooling, automation")],
         low_fit="non-technical sales, pure design roles",
         iem="software and AI product work", req="2nd-year: needs junior-friendly stack; summer only"),
    dict(fam="cs_ai", degree="Data Science M.Sc.", year="final-year M.Sc.",
         cities=["Helsinki", "Tampere"], remote="remote ok within EU",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(ft_from="2027-03-01"),
         strengths=["thesis on time-series forecasting", "scikit-learn and PyTorch", "SQL and dbt", "Kaggle medals"],
         tech=["no production cloud ownership", "no Spark at scale"], gaps=["wants graduate-level roles", "no full-time permanent hesitation"],
         tracks=[("Data Scientist / ML Engineer (Graduate)", 85, 100, "forecasting, ML systems"),
                 ("Analytics Engineering", 75, 95, "dbt, warehouses, BI"),
                 ("Quant / Risk Analytics", 65, 85, "finance-facing data roles")],
         low_fit="pure web front-end, sales, manual work",
         iem="data/ML roles with measurable impact", req="final-year M.Sc., full-time from March 2027 is fine"),
    dict(fam="operations", degree="Industrial Engineering B.Sc.", year="3rd-year",
         cities=["Turku", "Tampere"], remote="on-site preferred",
         langs=dict(fi="native", en="fluent", sv="basic"), sv_ok=False,
         sched=_sched(summer_only=True),
         strengths=["lean and six-sigma yellow belt", "production planning coursework", "Excel/VBA", "summer job in logistics"],
         tech=["no SAP", "no Python"], gaps=["no shift work; day-time roles only", "no engineering internship beyond logistics"],
         tracks=[("Production & Operations Planning", 80, 100, "planning, scheduling, continuous improvement"),
                 ("Quality & Process Engineering", 65, 85, "quality analytics, root-cause"),
                 ("Project Coordination", 60, 80, "factory project support")],
         low_fit="shift-based line work, sales, pure IT",
         iem="manufacturing operations improvement", req="3rd-year; no SAP/Python; day-time summer roles"),
    dict(fam="operations", degree="Industrial Engineering & Management M.Sc.", year="2nd-year M.Sc.",
         cities=["Oulu", "Tampere", "Jyväskylä"], remote="hybrid ok",
         langs=dict(fi="native", en="fluent", sv="working"), sv_ok=True,
         sched=_sched(pt=24, ft_from="2027-06-01"),
         strengths=["service operations design", "simulation modelling", "team lead experience", "Finnish/Swedish bilingual"],
         tech=["limited Power BI", "no process-mining tools"], gaps=["wants thesis-linked roles", "no full-time before June 2027"],
         tracks=[("Operations Analytics & Planning", 80, 100, "capacity planning, simulation, KPI"),
                 ("Service Design & Process Improvement", 70, 90, "customer-journey process analysis"),
                 ("Healthcare & Public-sector Operations", 60, 80, "hospital or municipal operations")],
         low_fit="shift work, call-centre sales",
         iem="operations analytics and improvement", req="part-time <=24h in semester; no process-mining tools"),
    dict(fam="supply_chain", degree="Logistics & Supply Chain Management M.Sc.", year="1st-year M.Sc.",
         cities=["Helsinki", "Vantaa", "Kotka"], remote="hybrid ok",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(pt=16),
         strengths=["inventory optimisation", "demand forecasting", "customs/Incoterms knowledge", "Excel + Python"],
         tech=["no SAP IBP", "no TMS tooling"], gaps=["16h/week cap", "no international experience"],
         tracks=[("Supply Chain Planning & Analytics", 80, 100, "S&OP, demand planning, inventory"),
                 ("Procurement & Sourcing Analyst", 70, 90, "category analysis, supplier management"),
                 ("Logistics Coordination", 55, 75, "freight and warehouse coordination")],
         low_fit="warehouse floor, driving, shift work",
         iem="supply chain planning and analytics", req="16h/week; no SAP IBP; M.Sc. 1st-year"),
    dict(fam="supply_chain", degree="Industrial Management B.Sc.", year="2nd-year",
         cities=["Turku", "Kotka", "Helsinki"], remote="on-site only",
         langs=dict(fi="native", en="fluent", sv="fluent"), sv_ok=True,
         sched=_sched(summer_only=True),
         strengths=["Swedish-speaking port-city background", "logistics coursework", "Excel", "forklift-free office summer jobs"],
         tech=["no SQL", "no ERP"], gaps=["only second-year", "no prior supply chain internship"],
         tracks=[("Shipping, Port & Maritime Logistics", 80, 100, "port operations analytics, shipping coordination"),
                 ("Procurement Trainee", 65, 85, "purchasing support"),
                 ("Customs & Trade Compliance", 60, 80, "trade documentation")],
         low_fit="warehouse picking, shifts, sales",
         iem="ports, shipping and trade logistics", req="2nd-year; summer-only; Swedish-required roles are fine"),
    dict(fam="biotech", degree="Biotechnology M.Sc.", year="2nd-year M.Sc.",
         cities=["Turku", "Helsinki", "Espoo"], remote="on-site (lab) or hybrid (analytics)",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(ft_from="2027-06-01"),
         strengths=["cell-culture and qPCR lab skills", "R for bioinformatics", "GMP/GLP training", "thesis in diagnostics"],
         tech=["no Python pipelines", "no regulatory affairs experience"], gaps=["leans to lab roles but open to commercial biotech", "no industry internship"],
         tracks=[("Biotech R&D / Lab Associate", 80, 100, "assay development, QC lab"),
                 ("Regulatory & Quality Affairs", 65, 85, "GMP documentation, QA"),
                 ("Biotech Business Development Intern", 65, 85, "market analysis for life-science firms")],
         low_fit="clinical shift nursing, retail pharmacy sales",
         iem="diagnostics and biopharma, commercial or lab", req="M.Sc. lab skills present; no Python pipelines; full-time from June 2027"),
    dict(fam="biotech", degree="Bioinformatics M.Sc.", year="1st-year M.Sc.",
         cities=["Helsinki", "Espoo"], remote="remote ok within EU",
         langs=dict(fi="none", en="fluent", sv="none"), sv_ok=False, en_only=True,
         sched=_sched(pt=20),
         strengths=["genomics data analysis", "Nextflow/Snakemake pipelines", "Python and R", "statistics"],
         tech=["no wet-lab experience", "limited cloud"], gaps=["English-only", "20h/week cap during semester"],
         tracks=[("Bioinformatics / Computational Biology", 85, 100, "omics pipelines, ML for biology"),
                 ("Health Data Science", 75, 95, "real-world data, biostatistics"),
                 ("Life-science Software", 60, 80, "data platforms for labs")],
         low_fit="wet-lab-only roles, sales, Finnish-only roles",
         iem="computational biology and health data", req="no wet-lab; part-time; English only"),
    dict(fam="marketing", degree="Marketing B.Sc.", year="1st-year",
         cities=["Helsinki", "Tampere"], remote="hybrid ok",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(summer_only=True, pt=20),
         strengths=["social-media content creation", "Canva/Adobe basics", "writing", "student-event marketing"],
         tech=["no Google Analytics/ads certification", "no CRM tooling"], gaps=["first-year, no internship", "no analytics depth"],
         tracks=[("Brand & Content Marketing", 75, 95, "content, social, campaigns"),
                 ("Growth & Digital Marketing", 70, 90, "paid, SEO, lifecycle"),
                 ("Marketing Analytics Junior", 60, 80, "reporting and dashboards")],
         low_fit="cold-calling sales, door-to-door, shift work",
         iem="creative-commercial brand and growth", req="1st-year; no analytics certs; summer or <=20h"),
    dict(fam="marketing", degree="Marketing & International Business M.Sc.", year="1st-year M.Sc.",
         cities=["Tampere", "Helsinki", "Turku"], remote="hybrid ok",
         langs=dict(fi="native", en="fluent", sv="working"), sv_ok=True,
         sched=_sched(pt=20, ft_from="2027-09-01"),
         strengths=["B2B marketing coursework", "HubSpot basics", "market research", "Swedish-language copywriting"],
         tech=["no SQL", "limited marketing automation"], gaps=["wants B2B SaaS exposure", "full-time only from September 2027"],
         tracks=[("B2B Marketing & Demand Generation", 80, 100, "campaigns, ABM, funnel analysis"),
                 ("Product Marketing", 75, 95, "positioning, launches"),
                 ("Market Research & Insights", 65, 85, "research analyst")],
         low_fit="B2C door sales, pure graphic design, shift work",
         iem="B2B SaaS marketing and product marketing", req="M.Sc. 1st-year; limited automation tooling; Sep 2027 full-time"),
    dict(fam="wide_open", degree="Industrial Engineering & Management M.Sc.", year="1st-year M.Sc.",
         cities=["Tampere", "Helsinki", "Espoo"], remote="remote ok",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(pt=20, ft_from="2027-06-01"),
         strengths=["quantitative analysis", "Python and Excel", "consulting-club projects", "adapts quickly across industries"],
         tech=["no BI tools"], gaps=["no strong domain preference"],
         tracks=[("Any analytical role", 60, 95, "analyst roles in strategy, finance, operations, data, commercial"),
                 ("Any commercial role with a learning curve", 55, 85, "GTM, sales ops, partnerships"),
                 ("Startup and scale-up generalist", 60, 85, "founder's associate, business operations")],
         low_fit="manual labour and quota-based B2C door sales",
         iem="wide open: anything analytical or commercial is fine", req="M.Sc. 1st-year; part-time until June"),
    dict(fam="wide_open", degree="Economics & Business Analytics M.Sc.", year="1st-year M.Sc.",
         cities=["Tampere"], remote="remote ok",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(summer_only=True),
         strengths=["econometrics", "R and Python", "report writing", "teaching assistant experience"],
         tech=["no cloud"], gaps=["open to anything business-relevant"],
         tracks=[("Analytical roles of any kind", 60, 90, "economic analysis, business analytics, risk, research"),
                 ("Commercial trainee roles", 55, 85, "sales, key account, marketing analytics"),
                 ("Operations & planning", 55, 80, "supply chain, procurement, planning")],
         low_fit="manual work, shift work",
         iem="open-minded; interest is high for most office-based business roles", req="Summer-only; Tampere or remote"),
    dict(fam="wide_open", degree="International Business B.Sc.", year="3rd-year",
         cities=["Helsinki", "Tampere", "Turku", "Oulu"], remote="fully remote anywhere in Finland ok",
         langs=dict(fi="none", en="fluent", sv="none"), sv_ok=False, en_only=True,
         sched=_sched(pt=20),
         strengths=["international exchange year", "cross-cultural teamwork", "analytical case studies", "Excel and PowerPoint"],
         tech=["no coding"], gaps=["no Finnish", "needs English-working-language employers"],
         tracks=[("Any analytical or commercial role in English", 60, 90, "business analyst, sales ops, marketing, finance, strategy"),
                 ("International business development", 65, 90, "export, partnerships"),
                 ("Customer success / operations", 55, 80, "SaaS customer-facing")],
         low_fit="roles requiring Finnish, manual labour",
         iem="broad: any English-language analytical/commercial work", req="3rd-year; English only; <=20h/week"),
    dict(fam="wide_open", degree="Industrial Engineering & Management M.Sc.", year="final-year M.Sc.",
         cities=["Helsinki", "Turku"], remote="hybrid ok",
         langs=dict(fi="native", en="fluent", sv="working"), sv_ok=True,
         sched=_sched(ft_from="2027-01-10"),
         strengths=["thesis with a company partner", "SQL and Python", "project leadership", "Finnish/Swedish/English"],
         tech=["no cloud engineering"], gaps=["wants graduate-level starting roles", "no strong sector preference"],
         tracks=[("Any graduate analytical or business role", 60, 95, "analyst, consultant, planner, product, finance"),
                 ("Rotational graduate programmes", 70, 90, "large-employer graduate schemes"),
                 ("Scale-up business operations", 60, 85, "BizOps, strategy and ops")],
         low_fit="manual labour, door-to-door sales",
         iem="broad: strong interest in nearly any graduate business role", req="final-year; full-time from Jan 2027 fine"),
    dict(fam="wide_open", degree="Business Information Systems B.Sc.", year="1st-year",
         cities=["Oulu", "Jyväskylä"], remote="remote ok",
         langs=dict(fi="native", en="fluent", sv="none"), sv_ok=False,
         sched=_sched(summer_only=True, pt=12),
         strengths=["curiosity", "basic Python", "Excel", "sports-club treasurer"],
         tech=["no databases", "no web development"], gaps=["very early stage", "no internships yet"],
         tracks=[("Any entry-level analytical, IT-business or commercial trainee role", 55, 90, "junior analyst, IT-business, marketing, ops"),
                 ("Customer-facing office roles", 50, 75, "customer success, sales support"),
                 ("Early-career summer trainee programmes", 60, 85, "company summer schemes")],
         low_fit="shift-based manual work",
         iem="wide open: anything entry-level and office-based", req="1st-year; summer only or <=12h/week"),
    dict(fam="finance_pe", degree="Financial Mathematics M.Sc.", year="final-year M.Sc.",
         cities=["Helsinki"], remote="hybrid ok",
         langs=dict(fi="native", en="fluent", sv="working"), sv_ok=True,
         sched=_sched(ft_from="2027-02-01"),
         strengths=["stochastic calculus", "Python/NumPy quant prototyping", "risk models (VaR)", "SQL"],
         tech=["no C++ low-latency", "no Bloomberg API"], gaps=["wants quant/risk, not sales", "no front-office internship"],
         tracks=[("Quantitative Analyst / Risk Modelling", 85, 100, "market/credit risk, pricing"),
                 ("Asset Management Analytics", 75, 95, "portfolio construction, research"),
                 ("Banking Treasury & ALM", 65, 85, "ALM, liquidity analytics")],
         low_fit="retail banking sales, bookkeeping",
         iem="quant, risk and investing", req="final-year M.Sc.; strong maths/Python; full-time from Feb 2027"),
]


def _strengths_line(rng: random.Random, items: list[str]) -> str:
    items = items[:]
    rng.shuffle(items)
    return ", ".join(items)


def _lang_line(spec: dict) -> str:
    l = spec["langs"]
    parts = []
    if l["fi"] == "native":
        parts.append("Finnish (native)")
    if l["en"]:
        parts.append(f"English ({l['en']})")
    if l["sv"] in ("working", "fluent"):
        parts.append(f"Swedish ({l['sv']})")
    return ", ".join(parts)


def _language_gate(spec: dict) -> str:
    l = spec["langs"]
    out = []
    if l["fi"] == "none":
        out.append("Finnish-required roles are `language_verdict: \"FAIL\"` (English-working-language employers only).")
    else:
        out.append("Finnish and English roles are `PASS`.")
    if l["sv"] in ("working", "fluent"):
        out.append("Swedish-required or Swedish-preferred roles are acceptable (`PASS`).")
    else:
        out.append("Swedish-required roles are `FAIL`; Swedish only as a nice-to-have is `FLAG`.")
    return " ".join(out)


def _availability(s: dict) -> str:
    parts = []
    if s["summer_only"]:
        parts.append(f"{SUMMER} full-time internships only (*kesätyö*)")
    if s["max_parttime_hours_semester"]:
        parts.append(f"part-time up to {s['max_parttime_hours_semester']} h/week during semesters")
    if s["fulltime_from"]:
        parts.append(f"full-time possible from {s['fulltime_from']}")
    if s["no_shift_work"]:
        parts.append("no shift work or evening/weekend rota")
    return "; ".join(parts) + "."


def _schedule_gate(s: dict) -> str:
    out = []
    if s["summer_only"] and not s["fulltime_from"]:
        out.append("Full-time roles outside summer 2027 are `schedule_verdict: \"FAIL\"` unless <= 20 h/week.")
    if s["max_parttime_hours_semester"]:
        out.append(f"Semester-time roles above {s['max_parttime_hours_semester']} h/week are `FAIL`; unclear hours are `FLAG`.")
    if s["fulltime_from"]:
        out.append(f"Roles starting before {s['fulltime_from']} that demand full-time are `FAIL`; later starts are `PASS`.")
    if s["no_shift_work"]:
        out.append("Shift/rota work is `FAIL`.")
    return " ".join(out)


def _render(spec: dict, rng: random.Random) -> str:
    wide = spec["fam"] == "wide_open"
    cities = ", ".join(spec["cities"])
    lines = ["## Candidate Snapshot",
             f"- **Stage:** {spec['year'].replace(' M.Sc.', '')} {spec['degree']} student in Finland.",
             f"- **Target Locations:** {cities}; {spec['remote']}.",
             f"- **Working Languages:** {_lang_line(spec)}.",
             f"- **Availability:** {_availability(spec['sched'])}",
             f"- **Core Strengths:** {_strengths_line(rng, spec['strengths'])}.",
             "",
             "## Career Tracks (Priority Order)"]
    for i, (name, lo, hi, text) in enumerate(spec["tracks"], 1):
        lines.append(f"{i}. **{name} (`career: {lo}–{hi}`):** {text}.")
    lines.append(f"{len(spec['tracks']) + 1}. **Low Fit (`career: 0–40`):** {spec['low_fit']}.")
    lines += ["", "## Dual-Meter Guidance"]
    if wide:
        lines.append(f"- **`interest_iem`:** {spec['iem']}. Preferences are intentionally wide open: score any "
                     "analytical, commercial or business-facing role 60+ and reserve low scores for the Low Fit track.")
    else:
        lines.append(f"- **`interest_iem`:** driven by track fit and learning curve: {spec['iem']}. "
                     "Ignore study stage and tool gaps when scoring interest.")
    lines.append(f"- **`requirements_match`:** driven only by realistic fit to what the employer asks: {spec['req']}. "
                 "A dream-track role can have high interest but low requirements match; do not blend the two meters.")
    lines += ["", "## Hard Gates",
              f"- **Location:** {cities}"
              + ("" if "remote" not in spec["remote"] else " or remote as stated")
              + "; other cities are `FAIL`, unclear on-site location is `FLAG`.",
              f"- **Language:** {_language_gate(spec)}",
              f"- **Schedule:** {_schedule_gate(spec['sched'])}"]
    lines += ["", "## Score Anchors"]
    if wide:
        lines += ["- **80–100 (`Dream`):** analytical or commercial trainee role with clear mentorship in a target city.",
                  "- **60–79 (`Strong`):** any reasonable analytical or commercial role that passes all gates.",
                  "- **55–59 (`Stretch`):** acceptable but unremarkable; still worth a ping.",
                  "- **0–54 (`Skip`):** Low Fit track or a failed hard gate."]
    else:
        lo = spec["tracks"][0][1]
        lines += [f"- **{lo + 5}–100 (`Dream`):** top-track role in a target city passing all gates.",
                  f"- **70–{lo + 4} (`Strong`):** clear second-track role with a strong learning curve.",
                  "- **55–69 (`Stretch`):** interesting but with explicit stage, tool or schedule stretch; keep `⚠` flags.",
                  "- **0–54 (`Skip`):** misaligned domain, failed hard gate or unreachable seniority."]
    gaps = spec["tech"] + spec["gaps"]
    lines += ["", "## Known Gaps (flag with `⚠`, do NOT auto-reject)"]
    lines += [f"- {g}." for g in gaps]
    return "\n".join(lines) + "\n"


def _metadata(spec: dict) -> dict:
    l = spec["langs"]
    return {
        "family": spec["fam"],
        "wide_open": spec["fam"] == "wide_open",
        "study_stage": f"{spec['year']} {spec['degree']}",
        "locations": spec["cities"],
        "remote_policy": spec["remote"],
        "languages": {"fi": l["fi"], "en": l["en"], "sv": l["sv"]},
        "language_gate": "EN-only" if spec.get("en_only") else ("FI+EN+SV" if spec["sv_ok"] else "FI+EN"),
        "swedish_required_ok": spec["sv_ok"],
        "schedule": dict(spec["sched"]),
        "tech_gaps": list(spec["tech"]),
        "tracks": [{"name": n, "career_range": [lo, hi]} for n, lo, hi, _ in spec["tracks"]],
    }


def generate_profiles(seed: int = 7, count: int = 25) -> list[dict]:
    if not 1 <= count <= len(SPECS):
        raise ValueError(f"--count must be between 1 and {len(SPECS)}")
    out = []
    for i, spec in enumerate(SPECS[:count], 1):
        rng = random.Random(f"{seed}:{i}")
        out.append({"profile_id": f"syn-{i:02d}", "metadata": _metadata(spec),
                    "rubric_markdown": _render(spec, rng)})
    return out


def load_profiles(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate fictional early-career candidate rubrics (deterministic, seeded).",
        epilog="Example: python training/synthetic_profiles.py --out profiles.jsonl --seed 7 --count 25",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output profiles.jsonl path.")
    ap.add_argument("--seed", type=int, default=7, help="Seed for phrasing/ordering variation (default 7).")
    ap.add_argument("--count", type=int, default=25, help="Number of profiles, 1-25 (default 25).")
    args = ap.parse_args(argv)
    profiles = generate_profiles(args.seed, args.count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for p in profiles:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"wrote {len(profiles)} profiles to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
