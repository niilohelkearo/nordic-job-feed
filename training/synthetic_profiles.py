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


# ---------------------------------------------------------------------------
# Combinatorial profiles 26..N
#
# Every axis (family, wide-open, stage, location kind, language gate, schedule
# type, template, verbosity, voice, ...) is drawn from its own *balanced*
# sequence (proportional quotas, shuffled, built in blocks of 50 so that a
# smaller --count is always a prefix of a larger one). Phrase-level choices use
# a per-profile random.Random(f"{seed}:{i}"). Never Python hash().
# ---------------------------------------------------------------------------

FIRST_GENERATED = len(SPECS) + 1
MAX_COUNT = 5000
_BLOCK = 50

# name: fields of study, strengths, tech gaps, tracks [(name, text)], low-fit, interest drivers
FAMILIES: dict[str, dict] = {
    "iem": dict(
        fields=["Industrial Engineering & Management", "Industrial Management", "Production Economics", "Engineering Management"],
        strengths=["process analytics and lean basics", "Excel and KPI dashboards", "operations research coursework", "cost modelling",
                   "project coordination in student clubs", "Python for data cleaning", "case-competition experience"],
        tech=["no ERP exposure", "no production SQL", "limited Power BI", "no Six Sigma certification", "no simulation tooling"],
        tracks=[("Business Analyst / Operations Excellence", "KPI design, lean, process analytics"),
                ("Corporate Strategy & Development", "market analysis, business cases"),
                ("Industrial Project Coordination", "PMO assistant, project controlling"),
                ("Cost & Performance Analytics", "controlling-style analytics at industrial firms"),
                ("Technology & Innovation Management", "tech scouting, roadmap analysis")],
        low=["manual factory floor work", "door-to-door sales", "pure recruiting", "plain data entry"],
        iem=["analytics-driven industrial and business roles", "ownership of a measurable process or KPI", "strategy-adjacent project work"]),
    "finance_pe": dict(
        fields=["Finance", "Economics", "Financial Mathematics", "Accounting & Finance"],
        strengths=["DCF and LBO modelling", "financial statement analysis", "stock-pitch club", "strong quantitative background",
                   "equity research coursework", "Excel modelling discipline", "investment-club analyst work"],
        tech=["no VBA", "no Bloomberg/FactSet", "light SQL only", "no Python", "no formal valuation internship"],
        tracks=[("Investment Banking / M&A Analyst", "valuation, pitch decks, deal support"),
                ("Private Equity / Venture Capital", "sourcing, due diligence, portfolio monitoring"),
                ("Corporate Finance & Treasury", "FP&A, treasury analytics"),
                ("Asset Management & Equity Research", "portfolio analytics, research"),
                ("Risk & Quant Analytics", "market and credit risk modelling")],
        low=["insurance sales", "call-centre work", "bookkeeping-only roles", "retail banking sales"],
        iem=["deals, investing and capital markets", "valuation and modelling work", "roles close to investment decisions"]),
    "consulting": dict(
        fields=["Industrial Engineering & Management", "Business & Technology", "Economics", "Information & Service Management"],
        strengths=["structured problem solving", "case-interview practice", "slide building", "stakeholder workshops",
                   "consulting-club involvement", "market sizing", "clear written communication"],
        tech=["no Alteryx/Tableau", "basic SQL only", "no consulting internship yet", "no change-management certification"],
        tracks=[("Management & Strategy Consulting", "business analyst intern, strategy case work"),
                ("Big-4 Advisory / Deals", "transaction services, risk advisory"),
                ("Technology & Digital Consulting", "IT advisory, analytics consulting"),
                ("In-house Strategy & Transformation", "internal consulting teams"),
                ("Public-sector Advisory", "policy and procurement advisory")],
        low=["IT support", "pure sales", "recruiting", "back-office administration"],
        iem=["classic strategy and advisory work", "varied client problems and steep learning", "problem-solving with senior exposure"]),
    "cs_ai": dict(
        fields=["Computer Science", "Data Science", "Software Engineering", "Artificial Intelligence", "Information Networks"],
        strengths=["Python and ML prototyping", "SQL and data pipelines", "full-stack web projects", "NLP coursework",
                   "open-source contributions", "hackathon experience", "cloud basics"],
        tech=["no production MLOps", "limited Kubernetes", "no C++ systems work", "no cloud certification", "thin statistics background"],
        tracks=[("ML / Data Science Intern", "modelling, experimentation, evaluation"),
                ("Software Engineer Intern", "backend or full-stack product development"),
                ("Data Engineering / Analytics Engineering", "pipelines, dbt, warehouses"),
                ("AI Product Prototyping", "applied LLM features at startups"),
                ("Research Assistant in Applied AI", "lab or industry research roles")],
        low=["IT helpdesk", "manual QA scripting only", "sales engineering quota roles", "pure project admin"],
        iem=["applied AI and data products with business impact", "building things users touch", "data roles with commercial context"]),
    "operations": dict(
        fields=["Industrial Management", "Process Engineering", "Mechanical Engineering", "Industrial Engineering & Management"],
        strengths=["process mapping", "lean manufacturing coursework", "shop-floor internship", "root-cause analysis",
                   "scheduling and capacity planning", "safety culture awareness", "Excel and basic SQL"],
        tech=["no MES/SAP experience", "no CAD", "no Six Sigma belt", "limited data tooling"],
        tracks=[("Operations Excellence / Continuous Improvement", "lean projects, KPI follow-up"),
                ("Production Planning & Scheduling", "capacity planning, S&OP support"),
                ("Plant Operations Analyst", "performance analytics at industrial sites"),
                ("Quality & Process Engineering", "process quality, deviations, audits"),
                ("Service Operations", "service delivery and field-ops coordination")],
        low=["pure software engineering", "sales quota roles", "financial advisory", "unpaid internships"],
        iem=["making production and service flows measurably better", "hands-on improvement projects", "operations roles with analytics"]),
    "supply_chain": dict(
        fields=["Logistics", "Supply Chain Management", "Industrial Engineering & Management", "International Business"],
        strengths=["supply and demand modelling", "spend analysis", "Excel and Power BI", "supplier-performance metrics",
                   "inventory theory coursework", "negotiation practice", "logistics thesis work"],
        tech=["no SAP or ERP", "no advanced planning tools", "limited SQL", "no customs/trade-compliance background"],
        tracks=[("Procurement & Sourcing Analyst", "spend analysis, supplier management"),
                ("Supply Chain Planning", "demand planning, S&OP"),
                ("Logistics & Transport Analytics", "network and route analytics"),
                ("Category Management Trainee", "category strategy at large buyers"),
                ("Supply Chain Risk & Sustainability", "supplier risk, emissions reporting")],
        low=["warehouse floor work", "door-to-door sales", "pure recruiting", "data entry"],
        iem=["procurement and supply-chain decisions with commercial weight", "planning and analytics at scale", "supplier and logistics strategy"]),
    "biotech": dict(
        fields=["Biotechnology", "Bioinformatics", "Pharmaceutical Sciences", "Biomedical Engineering", "Chemical Engineering"],
        strengths=["lab techniques", "R and Python for biological data", "GxP awareness", "scientific writing",
                   "statistics coursework", "bioinformatics pipelines", "interest in commercialisation"],
        tech=["no regulatory affairs experience", "no clinical-trial exposure", "limited machine learning", "no GMP training"],
        tracks=[("Biotech Business Development", "licensing, market assessment, partnering"),
                ("Pharma Commercial / Market Access Analyst", "pricing, access, forecasting"),
                ("Regulatory & Quality Affairs", "submissions, documentation, compliance"),
                ("Clinical Operations Assistant", "trial coordination, monitoring support"),
                ("Bioinformatics / Data Analyst", "omics and clinical data analysis")],
        low=["pure wet-lab technician shifts", "pharmacy counter work", "door-to-door sales", "plain administration"],
        iem=["science-meets-business roles", "commercialisation of life-science innovation", "data-heavy biotech work"]),
    "marketing": dict(
        fields=["Marketing", "International Business", "Business Administration", "Communication & Media"],
        strengths=["campaign analytics", "copywriting", "social-media growth experiments", "Google Analytics",
                   "brand-strategy coursework", "A/B testing basics", "event organising"],
        tech=["no marketing-automation tools", "no SQL", "no paid-ads budget managed so far", "no design tools"],
        tracks=[("Growth / Performance Marketing", "acquisition experiments, funnels, analytics"),
                ("Brand & Content Marketing", "campaigns, storytelling, positioning"),
                ("Marketing Analytics", "attribution, dashboards, customer insight"),
                ("Product Marketing", "launch planning, messaging"),
                ("Community & Partnerships", "ecosystem building, events")],
        low=["telemarketing", "door-to-door sales", "pure admin", "unpaid content work"],
        iem=["growth and brand work tied to measurable results", "marketing roles with data", "launch and positioning work"]),
    "energy": dict(
        fields=["Energy Technology", "Electrical Engineering", "Environmental Engineering", "Industrial Engineering & Management"],
        strengths=["power-market basics", "energy-system modelling", "Python and Excel", "sustainability reporting",
                   "heat and power coursework", "emissions accounting", "thesis on flexibility"],
        tech=["no power-system simulation tools", "limited trading-system exposure", "no PLC experience", "no GIS"],
        tracks=[("Energy Market & Trading Analyst", "power-market analytics, forecasting"),
                ("Renewables Project Development", "wind, solar and storage business cases"),
                ("Sustainability & ESG Analytics", "emissions, reporting, strategy"),
                ("Grid & Utility Analytics", "network and asset analytics"),
                ("Energy Strategy & Policy", "market design and regulation analysis")],
        low=["electrical installation work", "door-to-door energy sales", "pure CAD drafting", "shift-based plant operation"],
        iem=["energy transition and market roles", "analytics on power and heat systems", "project-development and strategy work"]),
    "sales": dict(
        fields=["Business Administration", "Marketing", "International Business", "Industrial Engineering & Management"],
        strengths=["B2B outreach", "negotiation and presentation skills", "CRM basics", "resilience under targets",
                   "customer-interview experience", "sales-club leadership", "structured pipeline follow-up"],
        tech=["no Salesforce admin experience", "no technical-product background", "no SQL", "limited account-planning experience"],
        tracks=[("B2B Sales Development / SDR", "outbound prospecting, qualification"),
                ("Account Management Trainee", "key-account growth, renewals"),
                ("Sales Operations / RevOps", "pipeline analytics, tooling, forecasting"),
                ("Business Development", "partnerships and new-market entry"),
                ("Technical Sales / Solutions Trainee", "pre-sales support for technical products")],
        low=["door-to-door B2C sales", "telemarketing scripts", "pure bookkeeping", "factory floor work"],
        iem=["commercial roles with ownership of a number", "B2B sales and business development", "revenue operations and growth"]),
    "public_policy": dict(
        fields=["Public Administration", "Political Science", "Economics", "Social Sciences", "Environmental Policy"],
        strengths=["policy analysis and briefing notes", "quantitative methods in R", "stakeholder mapping", "writing for decision-makers",
                   "regulatory-impact coursework", "EU affairs interest", "research-assistant experience"],
        tech=["no GIS or data-viz tooling", "limited Python", "no legal training", "no EU-institution experience"],
        tracks=[("Policy Analyst / Advisor Intern", "ministry, agency or think-tank analysis"),
                ("EU Affairs & Public Affairs", "monitoring and advocacy"),
                ("Public-sector Digitalisation", "service design, data and procurement"),
                ("Research & Evaluation", "impact evaluation, statistics"),
                ("Regulatory & Compliance Analyst", "regulation tracking in industry")],
        low=["commission-only sales", "call-centre work", "pure data entry", "retail floor roles"],
        iem=["policy, regulation and public-interest analysis", "work shaping decisions in public institutions", "evidence-based advisory"]),
    "product_ux": dict(
        fields=["Information Networks", "Design & Technology", "Business & Technology", "Human-Computer Interaction", "Industrial Design"],
        strengths=["user interviews", "Figma prototyping", "product analytics basics", "roadmap writing",
                   "usability testing", "workshop facilitation", "light front-end coding"],
        tech=["no production A/B-testing experience", "no SQL", "limited design-systems work", "no research-ops tooling"],
        tracks=[("Product Management Intern", "discovery, roadmap, prioritisation"),
                ("UX / Product Design Intern", "research, flows, prototypes"),
                ("Product Analyst", "funnels, experiments, metrics"),
                ("UX Research Assistant", "interviews, synthesis, usability studies"),
                ("Founder's Associate (product-led)", "early-stage product and ops")],
        low=["pure project admin", "commission sales", "graphic production only", "manual testing only"],
        iem=["product and user-centred roles with visible ownership", "discovery and shaping of what gets built", "product work at growth-stage firms"]),
}
_FAM_KEYS = ["iem", "finance_pe", "consulting", "cs_ai", "operations", "supply_chain", "biotech", "marketing",
             "energy", "sales", "public_policy", "product_ux"]

_WIDE_TRACKS = [
    ("Any analytical or commercial role", "business analyst, operations, finance, marketing analytics, strategy"),
    ("Trainee and graduate programmes", "rotational schemes at large employers"),
    ("Startup generalist", "ops, growth, partnerships, BizOps"),
    ("Customer-facing office roles", "customer success, sales support, account support"),
    ("Project and coordination roles", "project assistant, PMO, programme coordination"),
    ("Entry-level IT-business roles", "junior analyst, product support, no-code tooling"),
]
_WIDE_LOW = ["manual labour", "door-to-door sales", "shift-based production work", "commission-only telemarketing"]

_STAGES = [("1st-year", "B.Sc.", 11), ("2nd-year", "B.Sc.", 13), ("3rd-year", "B.Sc.", 14), ("1st-year", "M.Sc.", 14),
           ("final-year", "M.Sc.", 14), ("fresh graduate", "M.Sc.", 8), ("exchange student", "B.Sc.", 8), ("career-switcher", "M.Sc.", 8)]
_PRIOR_JOBS = ["nurse", "electrician", "retail shift manager", "sous-chef", "warehouse coordinator", "primary-school teacher",
               "sales representative", "paramedic", "carpenter", "bank teller", "bartender", "conscript instructor"]
_STAGE_GAPS = {
    "1st-year": ["very early in studies", "no internship history", "only introductory coursework"],
    "2nd-year": ["only two years of study", "no relevant internship yet", "limited work experience"],
    "3rd-year": ["B.Sc. thesis still ahead", "one short internship at most", "wants thesis time protected"],
    "final-year": ["thesis in progress", "wants graduate-level starting roles", "limited full-time experience"],
    "fresh graduate": ["no permanent-role track record", "junior salary expectations", "gap between thesis and first job"],
    "exchange student": ["only here for a limited period", "unfamiliar with the Finnish job market", "home-university credits still pending"],
    "career-switcher": ["new to the field despite prior work experience", "portfolio still thin", "older than a typical intern"],
}
_GAP_EXTRAS = ["unsure about the long-term specialisation", "has not worked in a large organisation", "limited network in the industry",
               "prefers structured onboarding", "weak presentation track record", "limited experience with English-only teams"]

_CITY_CAPITAL = ["Helsinki", "Espoo", "Vantaa"]
_CITY_BIG = ["Tampere", "Turku", "Oulu"]
_CITY_SMALL = ["Jyväskylä", "Lappeenranta", "Vaasa", "Kuopio", "Joensuu", "Lahti", "Rovaniemi", "Seinäjoki", "Pori", "Kajaani"]
_LOC_KINDS = [("capital", 20), ("single", 16), ("multi", 20), ("small", 14), ("remote_fi", 12), ("remote_eu", 8), ("relocation", 10)]
_LANG_GATES = [("FI+EN", 30), ("EN-only", 14), ("FI-only", 8), ("FI+EN+SV", 14), ("SV-required-ok", 10), ("EN+FI-partial", 24)]
_SCHED_TYPES = [("summer_only", 18), ("parttime", 18), ("fulltime_from", 16), ("thesis", 12), ("weekends_only", 8),
                ("summer_parttime", 12), ("flexible_no_shift", 10), ("summer_fulltime_from", 6)]
_STYLES = ["snapshot_bullets", "about_me_prose", "profile_kv", "track_table", "numbered_brief", "memo_sections", "gates_first", "plain_caps"]
_VERBOSITY = [("terse", 25), ("normal", 45), ("verbose", 30)]
_FT_DATES = [("2027-01-15", "mid-January 2027"), ("2027-02-01", "February 2027"), ("2027-06-01", "June 2027"),
             ("2027-08-01", "August 2027"), ("2027-09-01", "September 2027"), ("2028-01-08", "January 2028"),
             ("2027-05-15", "mid-May 2027")]


def _quota(rng: random.Random, weighted: list[tuple], n: int) -> list:
    total = sum(w[-1] for w in weighted)
    raw = [(k[0], n * k[-1] / total) for k in weighted]
    counts = {k: int(x) for k, x in raw}
    rest = sorted(raw, key=lambda kv: (-(kv[1] - int(kv[1])), str(kv[0])))
    for k, _ in rest[: n - sum(counts.values())]:
        counts[k] += 1
    seq = [k for k, c in counts.items() for _ in range(c)]
    rng.shuffle(seq)
    return seq


def _axis(seed: int, name: str, weighted: list[tuple], n: int) -> list:
    out: list = []
    block = 0
    while len(out) < n:
        out += _quota(random.Random(f"{seed}:axis:{name}:{block}"), weighted, _BLOCK)
        block += 1
    return out[:n]


def _w(options: list, weights: list[int] | None = None) -> list[tuple]:
    return [(o, (weights[i] if weights else 1)) for i, o in enumerate(options)]


def _range_word(lo: int) -> str:
    return ("very high" if lo >= 85 else "high" if lo >= 75 else "medium-high" if lo >= 65
            else "medium" if lo >= 55 else "low-medium")


def _pick(rng: random.Random, pool: list, k: int) -> list:
    return rng.sample(pool, min(k, len(pool)))


def _build_spec(seed: int, i: int, ax: dict) -> dict:
    """Assemble the data spec for generated profile number ``i`` (1-based)."""
    rng = random.Random(f"{seed}:{i}")
    j = i - FIRST_GENERATED
    fam_choice, wide = ax["family"][j], ax["wide"][j]
    mixed = fam_choice == "mixed"
    if mixed:
        keys = rng.sample(_FAM_KEYS, 2)
    else:
        keys = [fam_choice if fam_choice != "wide_open" else rng.choice(_FAM_KEYS)]
    primary = FAMILIES[keys[0]]
    stage, level = ax["stage"][j]
    field = rng.choice(primary["fields"])
    prior_job = None
    if stage == "career-switcher":
        prior_job = rng.choice(_PRIOR_JOBS)
        degree = f"Master's conversion programme in {field}"
        year = f"career-switcher (prior {prior_job})"
    else:
        degree = f"{field} {level}"
        year = stage
    # tracks
    n_tracks = 2 if ax["verb"][j] == "terse" else rng.choice([3, 3, 4] if ax["verb"][j] == "verbose" else [2, 3, 3, 4])
    if wide:
        pool, low_pool = _WIDE_TRACKS[:], _WIDE_LOW
    else:
        pool = [t for k in keys for t in FAMILIES[k]["tracks"]]
        low_pool = [x for k in keys for x in FAMILIES[k]["low"]]
    chosen = _pick(rng, pool, n_tracks)
    lo = rng.choice([55, 60, 65]) if wide else rng.choice([70, 75, 80, 85])
    tracks = []
    for name, text in chosen:
        hi = (95 if wide else 100) if not tracks else min(95 if wide else 100, lo + rng.choice([15, 20, 25]))
        tracks.append((name, lo, max(hi, lo + 10), text))
        lo = max(45, lo - rng.choice([5, 10]))
    low_fit = ", ".join(_pick(rng, low_pool, rng.choice([2, 3])))
    strengths = _pick(rng, [s for k in keys for s in FAMILIES[k]["strengths"]], rng.choice([3, 4, 5]))
    tech = _pick(rng, [s for k in keys for s in FAMILIES[k]["tech"]], rng.choice([1, 2, 2, 3]))
    gaps = _pick(rng, _STAGE_GAPS[stage], rng.choice([1, 2])) + (_pick(rng, _GAP_EXTRAS, 1) if rng.random() < 0.4 else [])
    if wide:
        iem = rng.choice(["almost any business-facing role is fine", "wide open: anything analytical, commercial or entry-level",
                          "broad curiosity across sectors", "strong interest in nearly any graduate or trainee role"])
    else:
        iem = rng.choice([d for k in keys for d in FAMILIES[k]["iem"]])
    # locations
    kind = ax["loc"][j]
    if kind == "capital":
        cities = rng.sample(_CITY_CAPITAL, rng.choice([1, 2, 3]))
        remote = rng.choice(["hybrid ok", "on-site or hybrid only", "hybrid or remote within Finland ok"])
    elif kind == "single":
        cities = [rng.choice(_CITY_CAPITAL[:1] + _CITY_BIG)]
        remote = f"on-site or hybrid in {cities[0]} only"
    elif kind == "multi":
        cities = rng.sample(_CITY_CAPITAL[:2] + _CITY_BIG, rng.choice([2, 3]))
        remote = rng.choice(["hybrid ok", "hybrid or remote within Finland ok"])
    elif kind == "small":
        cities = rng.sample(_CITY_SMALL, rng.choice([1, 2])) + ([rng.choice(_CITY_BIG)] if rng.random() < 0.4 else [])
        remote = rng.choice(["hybrid ok", "remote ok within Finland", f"on-site or hybrid near {cities[0]}"])
    elif kind == "remote_fi":
        cities = [rng.choice(_CITY_BIG + _CITY_SMALL[:6])]
        remote = "fully remote ok within Finland"
    elif kind == "remote_eu":
        cities = [rng.choice(_CITY_CAPITAL[:1] + _CITY_BIG)]
        remote = "fully remote ok anywhere in the EU"
    else:
        cities = rng.sample(_CITY_CAPITAL[:2] + _CITY_BIG + _CITY_SMALL[:4], rng.choice([1, 2]))
        remote = "open to relocating anywhere in Finland"
    # languages
    gate = ax["lang"][j]
    sv_ok = en_only = False
    if gate == "FI+EN":
        langs = dict(fi="native", en=rng.choice(["fluent", "fluent", "native"]), sv=rng.choice(["none", "basic", "none"]))
        gate_name = "FI+EN"
    elif gate == "EN-only":
        langs, gate_name, en_only = dict(fi="none", en=rng.choice(["fluent", "native"]), sv="none"), "EN-only", True
    elif gate == "FI-only":
        langs, gate_name = dict(fi="native", en="basic", sv="none"), "FI-only"
    elif gate == "FI+EN+SV":
        langs, gate_name, sv_ok = dict(fi="native", en="fluent", sv=rng.choice(["working", "fluent"])), "FI+EN+SV", True
    elif gate == "SV-required-ok":
        langs, gate_name, sv_ok = dict(fi="native", en="fluent", sv="native"), "SV-required-ok", True
    else:
        lvl = rng.choice(["A2", "B1", "B1", "B2"])
        langs, gate_name = dict(fi=lvl, en=rng.choice(["fluent", "native"]), sv="none"), f"EN+FI-{lvl}"
    # schedule
    st = ax["sched"][j]
    ft_iso, ft_words = rng.choice(_FT_DATES)
    hours = rng.choice([8, 10, 12, 15, 16, 20, 24, 25, 30])
    ns = rng.random() < 0.7
    if st == "summer_only":
        sched = _sched(summer_only=True, no_shift=ns)
    elif st == "parttime":
        sched = _sched(pt=hours, no_shift=ns)
    elif st == "fulltime_from":
        sched = _sched(ft_from=ft_iso, no_shift=ns)
    elif st == "thesis":
        sched = _sched(pt=hours, ft_from=ft_iso, no_shift=ns)
    elif st == "weekends_only":
        hours = min(hours, 16)
        sched = _sched(pt=hours, no_shift=False)
    elif st == "summer_parttime":
        sched = _sched(summer_only=True, pt=hours, no_shift=ns)
    elif st == "summer_fulltime_from":
        sched = _sched(summer_only=True, ft_from=ft_iso, no_shift=ns)
    else:
        sched = _sched(no_shift=True)
    return dict(
        fam="wide_open" if wide else ("mixed" if mixed else keys[0]), keys=keys, wide=wide, mixed=mixed,
        degree=degree, year=year, stage_kind=stage, prior_job=prior_job,
        cities=cities, remote=remote, loc_kind=kind, langs=langs, sv_ok=sv_ok, en_only=en_only,
        gate_name=gate_name, sched=sched, sched_type=st, ft_words=ft_words, hours=hours,
        strengths=strengths, tech=tech, gaps=gaps, tracks=tracks, low_fit=low_fit, iem=iem,
        style=ax["style"][j], verbosity=ax["verb"][j], fp=ax["fp"][j], words=ax["words"][j],
        implicit_low=ax["implicit"][j], fi_lines=ax["fi"][j], anchors_on=ax["anchors"][j],
        gaps_on=ax["gaps_on"][j], extras=ax["extras"][j],
    )


# ----------------------------------------------------------------- text building

def _stage_phrase(sp_: dict) -> str:
    k, d = sp_["stage_kind"], sp_["degree"]
    if k == "fresh graduate":
        return f"a recent graduate ({d})"
    if k == "exchange student":
        return f"an exchange student ({d}) spending a year at a Finnish university"
    if k == "career-switcher":
        return f"a career-switcher (previously a {sp_['prior_job']}) now in a {d}"
    return f"a {k} {d} student in Finland"


def _langs_frag(sp_: dict) -> str:
    l, g = sp_["langs"], sp_["gate_name"]
    parts = []
    if g.startswith("EN+FI-"):
        parts.append(f"Finnish {l['fi']}")
    elif l["fi"] == "native":
        parts.append("Finnish (native)")
    else:
        parts.append("no Finnish")
    parts.append(f"English ({l['en']})")
    if l["sv"] in ("working", "fluent", "native"):
        parts.append(f"Swedish ({l['sv']})")
    elif l["sv"] == "basic":
        parts.append("basic Swedish")
    return ", ".join(parts)


def _lang_gate(sp_: dict, rng: random.Random) -> str:
    g = sp_["gate_name"]
    if g == "FI+EN":
        s = rng.choice(["Finnish- and English-language roles are `PASS`", "Roles in Finnish or English are `PASS`"])
        return s + "; Swedish-required roles are `FAIL`, Swedish as a nice-to-have is `FLAG`."
    if g == "EN-only":
        return rng.choice(["Finnish-required roles are `language_verdict: \"FAIL\"`; only English-working-language employers are `PASS`.",
                           "English-only: anything that needs Finnish or Swedish is `FAIL`, English-language roles are `PASS`."])
    if g == "FI-only":
        return rng.choice(["Finnish-only: roles needing fluent English (English as working language) are `FAIL`; Finnish-language roles are `PASS`, English as a nice-to-have is `FLAG`.",
                           "Works in Finnish only. English-required roles are `FAIL`; Finnish roles `PASS`; Swedish-required `FAIL`."])
    if g == "FI+EN+SV":
        return "Finnish, English and Swedish roles are all `PASS`; Swedish-required or Swedish-preferred roles are acceptable."
    if g == "SV-required-ok":
        return "Swedish-required roles are explicitly fine (`PASS`), as are Finnish and English roles; Swedish-speaking employers are a bonus."
    lvl = sp_["langs"]["fi"]
    return (f"Finnish {lvl} only: roles needing fluent or native Finnish are `FAIL`, roles where Finnish {lvl} suffices or is a nice-to-have "
            "are `PASS`/`FLAG`; English-working-language roles are `PASS`; Swedish-required are `FAIL`.")


def _avail_frag(sp_: dict) -> str:
    st, h, w, s = sp_["sched_type"], sp_["hours"], sp_["ft_words"], sp_["sched"]
    if st == "summer_only":
        t = f"{SUMMER} full-time internships only (*kesätyö*)"
    elif st == "parttime":
        t = f"part-time up to {h} h/week during semesters"
    elif st == "fulltime_from":
        t = f"full-time possible from {s['fulltime_from']} ({w})"
    elif st == "thesis":
        t = f"thesis worker: up to {h} h/week until {s['fulltime_from']} ({w}), full-time afterwards"
    elif st == "weekends_only":
        t = f"weekends only (Saturday-Sunday), up to {h} h/week"
    elif st == "summer_parttime":
        t = f"{SUMMER} full-time, otherwise part-time up to {h} h/week during semesters"
    elif st == "summer_fulltime_from":
        t = f"{SUMMER} full-time internship, then full-time from {s['fulltime_from']} ({w})"
    else:
        t = "flexible between part-time and full-time, no fixed season"
    if s["no_shift_work"]:
        t += "; no shift work or evening/weekend rota"
    return t


def _sched_gate(sp_: dict) -> str:
    st, h, s = sp_["sched_type"], sp_["hours"], sp_["sched"]
    ft = s["fulltime_from"]
    if st == "summer_only":
        out = [f"Full-time roles outside {SUMMER} are `schedule_verdict: \"FAIL\"` unless <= 20 h/week."]
    elif st == "parttime":
        out = [f"Semester-time roles above {h} h/week are `FAIL`; unclear hours are `FLAG`."]
    elif st == "fulltime_from":
        out = [f"Roles that demand full-time before {ft} are `FAIL`; starts on or after {ft} are `PASS`."]
    elif st == "thesis":
        out = [f"Until {ft}, anything above {h} h/week is `FAIL` (thesis period); full-time starts from {ft} are `PASS`."]
    elif st == "weekends_only":
        out = [f"Only weekend work (Saturday-Sunday) up to {h} h/week is `PASS`; weekday-bound or full-time roles are `FAIL`."]
    elif st == "summer_parttime":
        out = [f"{SUMMER} full-time is `PASS`; during semesters anything above {h} h/week is `FAIL`; other full-time is `FAIL`."]
    elif st == "summer_fulltime_from":
        out = [f"{SUMMER} internships and full-time roles starting from {ft} are `PASS`; full-time in between is `FAIL`."]
    else:
        out = ["Part-time and full-time are both `PASS`; only the shift-work rule is a hard schedule gate."]
    if s["no_shift_work"]:
        out.append("Shift/rota work is `FAIL`.")
    elif st == "weekends_only":
        out.append("Weekend rota is expected and fine.")
    return " ".join(out)


def _loc_gate(sp_: dict) -> str:
    c, k = ", ".join(sp_["cities"]), sp_["loc_kind"]
    if k == "remote_fi":
        return f"{c} or fully remote within Finland is `PASS`; on-site elsewhere is `FAIL`, unclear on-site location is `FLAG`."
    if k == "remote_eu":
        return f"{c} or fully remote anywhere in the EU is `PASS`; on-site elsewhere is `FAIL`, unclear location is `FLAG`."
    if k == "relocation":
        return f"Any Finnish city is `PASS` (relocation ok; preferred: {c}); roles abroad are `FAIL`, unclear location is `FLAG`."
    return f"{c} is `PASS`; other cities are `FAIL`, unclear on-site location is `FLAG`."


def _fi_line(sp_: dict) -> str:
    st, h, s = sp_["sched_type"], sp_["hours"], sp_["sched"]
    bits = {"summer_only": "Haen kesätyötä kesälle 2027.",
            "parttime": f"Osa-aikatyö, enintään {h} tuntia viikossa lukukauden aikana.",
            "fulltime_from": f"Kokopäivätyö mahdollinen alkaen {s['fulltime_from']}.",
            "thesis": f"Gradun teon aikana enintään {h} tuntia viikossa.",
            "weekends_only": f"Vain viikonloppuisin, enintään {h} tuntia viikossa.",
            "summer_parttime": "Kesätyö kesällä 2027, muuten osa-aikatyö.",
            "summer_fulltime_from": f"Kesätyö 2027, sen jälkeen kokopäivätyö alkaen {s['fulltime_from']}.",
            "flexible_no_shift": "Osa- tai kokopäivätyö käy."}[st]
    if s["no_shift_work"]:
        bits += " Ei vuorotyötä."
    return f"{bits} Sijainti: {', '.join(sp_['cities'])}."


def _anchors(sp_: dict, rng: random.Random) -> list[tuple[str, str, str]]:
    wide = sp_["wide"]
    top = sp_["tracks"][0][1]
    d_lo = rng.choice([80, 85, 90]) if wide else min(95, max(80, top + 5))
    s_lo = rng.choice([60, 65, 70]) if wide else rng.choice([65, 70, 75])
    st_lo = rng.choice([50, 55, 60])
    s_lo = min(s_lo, d_lo - 10)
    st_lo = min(st_lo, s_lo - 5)
    lab = rng.choice([("Dream", "Strong", "Stretch", "Skip"), ("Top pick", "Good", "Maybe", "Pass"),
                      ("Excellent", "Solid", "Borderline", "Ignore")])
    if wide:
        d = "any analytical, commercial or trainee role with real mentorship that passes all gates"
        s = "an acceptable role that passes every gate, even if unremarkable"
        m = "a role with a clear stage, tool or schedule stretch; keep the `⚠` flags"
        k = "Low Fit areas or a failed hard gate"
    else:
        d = "a top-track role passing all gates, with real ownership and a good learning curve"
        s = "a clear second-track role or strong-learning-curve role passing the gates"
        m = "interesting but with an explicit stage, tool or schedule stretch; keep `⚠` flags"
        k = "misaligned domain, failed hard gate or unreachable seniority"
    bands = [(f"{d_lo}–100", lab[0], d), (f"{s_lo}–{d_lo - 1}", lab[1], s),
             (f"{st_lo}–{s_lo - 1}", lab[2], m), (f"0–{st_lo - 1}", lab[3], k)]
    return [(f"{b} (`{n}`)", f"{b} ({n}): {t}" if False else t, f"{b} is {n.lower()}: {t}.") for b, n, t in bands]


_EXTRA_POOL = [
    "Prefer roles that name a concrete mentor, team or project over generic 'trainee' wording.",
    "Do not penalise interest for missing tools; only requirements_match moves with tooling gaps.",
    "If a posting is a recruiter ad with no named employer, cap both meters at 55.",
    "Unpaid roles are never interesting, whatever the title.",
    "A posting that asks for 3+ years of experience is a requirements_match problem, not an interest problem.",
    "Reward postings that mention thesis collaboration or a clear conversion path to a longer role.",
    "Titles like 'junior' or 'associate' are fine; 'senior' or 'lead' almost always means unreachable seniority.",
    "When hours or season are not stated, flag the schedule instead of failing it.",
    "A strong brand name alone should not raise interest; the work itself should.",
    "The stated working language decides the language gate, not the language of the posting text.",
    "Prefer employers that run structured onboarding and give visible ownership early.",
    "Roles that are mostly cold-calling or door-knocking sit at the bottom of the interest scale.",
]


def _build_sections(sp_: dict, rng: random.Random) -> dict:
    fp, verb = sp_["fp"], sp_["verbosity"]
    terse, verbose = verb == "terse", verb == "verbose"
    stage = _stage_phrase(sp_)
    cities = ", ".join(sp_["cities"])
    strengths = list(sp_["strengths"][:2] if terse else sp_["strengths"])
    rng.shuffle(strengths)
    sg = ", ".join(strengths)
    sec: dict[str, list[tuple[str, str, str]]] = {}
    frag_stage = stage[2:] if stage.startswith("a ") else (stage[3:] if stage.startswith("an ") else stage)
    sn = [("Stage", frag_stage, f"I am {stage}." if fp else f"The candidate is {stage}."),
          ("Target Locations", f"{cities}; {sp_['remote']}",
           f"I want to work in {cities} ({sp_['remote']})." if fp else f"Target locations are {cities} ({sp_['remote']})."),
          ("Working Languages", _langs_frag(sp_),
           f"My working languages: {_langs_frag(sp_)}." if fp else f"Working languages: {_langs_frag(sp_)}."),
          ("Availability", _avail_frag(sp_),
           f"My availability: {_avail_frag(sp_)}." if fp else f"Availability: {_avail_frag(sp_)}."),
          ("Core Strengths", sg, f"What I bring: {sg}." if fp else f"Strengths: {sg}.")]
    if verbose:
        why = rng.choice(["I would rather learn on real problems with a good mentor than collect brand names",
                          "I care more about ownership and a steep learning curve than about the employer's size",
                          "I want a role where the output is visible within a few weeks and feedback is direct"])
        sn.append(("Context", why, f"{why}; the ranges and gates below are meant to be applied literally, and I update them every semester."))
    if sp_["fi_lines"]:
        sn.append(("Huom.", _fi_line(sp_), _fi_line(sp_)))
    sec["snapshot"] = sn
    numeric = sp_["words"] == "numeric"
    sec["tracks"] = [(n, f"{lo}–{hi}" if numeric else _range_word(lo), t) for n, lo, hi, t in sp_["tracks"]]
    sec["low"] = [("Low Fit", "0–40" if numeric else "low", sp_["low_fit"])]
    gaps_t = ", ".join(sp_["tech"][:2])
    if sp_["wide"]:
        iem_opts = [f"{sp_['iem']}. Preferences are intentionally wide open: score any analytical, commercial or business-facing role 60+ and reserve low scores for Low Fit work.",
                    f"deliberately broad ({sp_['iem']}); most office-based roles deserve a decent score, only clearly unwanted work drops below 40."]
    else:
        iem_opts = [f"driven by track fit and the learning curve: {sp_['iem']}. Ignore study stage and tool gaps when scoring interest.",
                    f"how much the work itself appeals ({sp_['iem']}); the employer's brand and my current skill level do not matter here.",
                    f"the content of the role: {sp_['iem']}. Score it high when the day-to-day matches, even if I am under-qualified."]
    ys = sp_["stage_kind"]
    req_opts = [
        f"realistic fit to what the employer asks for, given my {ys} stage and gaps such as {gaps_t}.",
        f"hard requirements only: required tools, years of experience, degree stage ({ys}) and language. Do not let enthusiasm lift it.",
        f"how many of the stated must-haves can honestly be met today ({sp_['tech'][0]} is a known gap); a dream role may still score low here.",
        f"seniority and skills asked for versus what a {ys} candidate offers; schedule and language gates are handled separately.",
    ]
    iem_s, req_s = rng.choice(iem_opts), rng.choice(req_opts)
    mt = [("interest_iem", iem_s, f"For `interest_iem`: {iem_s}"),
          ("requirements_match", req_s, f"For `requirements_match`: {req_s} Never blend the two meters.")]
    if sp_["implicit_low"]:
        mt.append(("Not interested", sp_["low_fit"],
                   f"Work like {sp_['low_fit']} deserves low interest (career: 0–40) and a Skip."))
    sec["meters"] = mt
    sec["gates"] = [("Location", _loc_gate(sp_), _loc_gate(sp_)),
                    ("Language", _lang_gate(sp_, rng), None), ("Schedule", _sched_gate(sp_), _sched_gate(sp_))]
    sec["gates"][1] = ("Language", sec["gates"][1][1], sec["gates"][1][1])
    sec["anchors"] = _anchors(sp_, rng) if sp_["anchors_on"] else []
    gl = (sp_["tech"][:1] + sp_["gaps"][:1]) if terse else sp_["tech"] + sp_["gaps"]
    sec["gaps"] = [("Gap", g, g[0].upper() + g[1:] + ".") for g in gl] if sp_["gaps_on"] else []
    ex = []
    if sp_["extras"] or verbose:
        for e in _pick(rng, _EXTRA_POOL, rng.choice([3, 4, 5]) if verbose else 2):
            ex.append(("Note", e, e))
        if verbose:
            tails = ", ".join(t[0] for t in sp_["tracks"][:3])
            ex.append(("Order of preference", tails, f"When two postings tie on gates, prefer the one nearer the top of the list ({tails})."))
            ex.append(("Seasonality", _avail_frag(sp_), f"The schedule gate is strict: {_avail_frag(sp_)}."))
            t0 = sp_["tracks"][0][0]
            low0 = sp_["low_fit"].split(",")[0]
            ex.append(("Example 1", f"{t0} in {sp_['cities'][0]} that passes every gate: high interest_iem, requirements_match depends on tools",
                       f"Worked example: a {t0} posting in {sp_['cities'][0]} that passes every gate deserves high `interest_iem`; "
                       f"`requirements_match` then depends only on tools and seniority."))
            ex.append(("Example 2", f"role centred on {low0}: interest below 30",
                       f"Worked example: a role centred on {low0} gets `interest_iem` below 30 even if the employer is famous."))
            ex.append(("Example 3", f"asks for {sp_['tech'][0].replace('no ', '')}: requirements_match drops, interest unchanged",
                       f"Worked example: a posting that requires {sp_['tech'][0].replace('no ', '')} lowers `requirements_match` "
                       "but leaves `interest_iem` unchanged; flag the gap with `⚠` instead of rejecting."))
            ex.append(("Why", "learn quickly, avoid dead-end roles, keep options open",
                       "In short: I want to learn quickly, avoid dead-end roles and keep my options open for the next step."))
    sec["extras"] = ex
    return sec


def _sent(s: str) -> str:
    s = s.strip()
    return s if s[-1] in ".!?" else s + "."


def _prose(items) -> str:
    return " ".join(_sent(c) for _a, _b, c in items if c)


def _track_lines(sp_: dict, sec: dict, mode: str) -> list[str]:
    tr, low = sec["tracks"], sec["low"]
    low_on = not (sp_["implicit_low"] and sp_["anchors_on"])
    out: list[str] = []
    if mode == "table":
        out += ["| Track | `career:` range | Examples |", "|---|---|---|"]
        out += [f"| {n} | {r} | {t} |" for n, r, t in tr]
        if low_on:
            out.append(f"| Low Fit | {low[0][1]} | {low[0][2]} |")
    elif mode == "prose":
        parts = [f"**{n}** (`career: {r}`) covers {t}." for n, r, t in tr]
        if low_on:
            parts.append(f"Low Fit (`career: {low[0][1]}`): {low[0][2]}.")
        out.append(" ".join(parts))
    else:
        num = mode == "numbered"
        rows = [(n, r, t) for n, r, t in tr] + ([("Low Fit", low[0][1], low[0][2])] if low_on else [])
        for k, (n, r, t) in enumerate(rows, 1):
            out.append(f"{k}. **{n} (`career: {r}`):** {t}." if num else f"- **{n} (`career: {r}`):** {t}.")
    return out


_STYLE_DEF = {
    "snapshot_bullets": dict(h="##", order=["snapshot", "tracks", "meters", "gates", "anchors", "gaps", "extras"],
                             names=dict(snapshot="Candidate Snapshot", tracks="Career Tracks (Priority Order)", meters="Dual-Meter Guidance",
                                        gates="Hard Gates", anchors="Score Anchors", gaps="Known Gaps (flag with `⚠`, do NOT auto-reject)", extras="Extra Rules"),
                             modes=dict(snapshot="bul", tracks="numbered", meters="bul", gates="bul", anchors="bul", gaps="bul", extras="bul")),
    "about_me_prose": dict(h="##", order=["snapshot", "tracks", "meters", "gates", "anchors", "gaps", "extras"],
                           names=dict(snapshot="About me", tracks="What I am looking for", meters="How to read interest vs. fit", gates="My non-negotiables",
                                      anchors="Scoring", gaps="Weak spots", extras="Other things to know"),
                           modes=dict(snapshot="prose", tracks="prose", meters="prose", gates="prose", anchors="prose", gaps="prose", extras="prose")),
    "profile_kv": dict(h="#", order=["snapshot", "gates", "tracks", "meters", "anchors", "gaps", "extras"],
                       names=dict(snapshot="Profile", tracks="Tracks", meters="Meters", gates="Gates", anchors="Anchors", gaps="Gaps", extras="Notes"),
                       modes=dict(snapshot="kv", tracks="dash", meters="kv", gates="kv", anchors="kv", gaps="inline", extras="dash")),
    "track_table": dict(h="##", order=["snapshot", "tracks", "gates", "meters", "anchors", "gaps", "extras"],
                        names=dict(snapshot="Snapshot", tracks="Career tracks", meters="Scoring the two meters", gates="Hard gates", anchors="Score bands",
                                   gaps="Known gaps", extras="House rules"),
                        modes=dict(snapshot="bul", tracks="table", meters="bul", gates="bul", anchors="bul", gaps="inline", extras="bul")),
    "numbered_brief": dict(h="###", order=["snapshot", "tracks", "gates", "meters", "gaps", "anchors", "extras"],
                           names=dict(snapshot="1. Who", tracks="2. Target roles", gates="3. Gates (hard filters)", meters="4. Meter definitions",
                                      gaps="5. Gaps", anchors="6. Calibration", extras="7. Misc"),
                           modes=dict(snapshot="bul", tracks="numbered", meters="bul", gates="bul", anchors="bul", gaps="bul", extras="bul")),
    "memo_sections": dict(h="##", order=["snapshot", "tracks", "meters", "gates", "gaps", "anchors", "extras"],
                          names=dict(snapshot="Background", tracks="Target roles", meters="Two separate meters", gates="Constraints", anchors="Calibration",
                                     gaps="Weak spots", extras="Judgement calls"),
                          modes=dict(snapshot="prose", tracks="dash", meters="prose", gates="bul", anchors="prose", gaps="inline", extras="prose")),
    "gates_first": dict(h="**", order=["gates", "snapshot", "tracks", "meters", "anchors", "gaps", "extras"],
                        names=dict(gates="GATES FIRST", snapshot="Who I am", tracks="Where I want to go", meters="Interest vs. requirements", anchors="Bands",
                                   gaps="Known gaps", extras="Reminders"),
                        modes=dict(gates="check", snapshot="bul", tracks="dash", meters="bul", anchors="bul", gaps="inline", extras="check")),
    "plain_caps": dict(h="caps", order=["snapshot", "gates", "tracks", "meters", "anchors", "gaps", "extras"],
                       names=dict(snapshot="CANDIDATE", gates="HARD GATES", tracks="CAREER TRACKS", meters="METER GUIDANCE", anchors="SCORE ANCHORS",
                                  gaps="KNOWN GAPS", extras="NOTES"),
                       modes=dict(snapshot="plain", gates="plain", tracks="dash", meters="plain", anchors="plain", gaps="inline", extras="dash")),
}
_H = {"##": "## {}", "#": "# {}", "###": "### {}", "**": "**{}**", "caps": "{}:"}


def _render_gen(sp_: dict, rng: random.Random) -> str:
    sec = _build_sections(sp_, rng)
    sd = _STYLE_DEF[sp_["style"]]
    terse = sp_["verbosity"] == "terse"
    out: list[str] = []
    for key in sd["order"]:
        items = sec[key]
        if not items:
            continue
        mode = sd["modes"][key]
        if terse and mode == "prose" and key == "snapshot":
            mode = "bul"
        out.append(_H[sd["h"]].format(sd["names"][key]))
        if key == "tracks":
            body = _track_lines(sp_, sec, mode if mode in ("table", "prose", "numbered") else "dash")
        elif mode == "bul":
            body = [f"- {c}" if key == "extras" else f"- **{a}:** {b}" for a, b, c in items]
        elif mode in ("kv", "plain"):
            body = [f"{a}: {b}" for a, b, _c in items]
        elif mode == "dash":
            body = [f"- {c}" if key == "extras" else f"- {a}: {b}" for a, b, c in items]
        elif mode == "check":
            body = [f"- [x] **{a}:** {b}" if key == "gates" else f"- [ ] {c}" for a, b, c in items]
        elif mode == "inline":
            body = ["; ".join(b for _a, b, _c in items) + "."]
        else:
            body = [_prose(items)]
        out += body + [""]
    return "\n".join(out).rstrip() + "\n"


def _gen_metadata(sp_: dict) -> dict:
    md = _metadata(sp_)
    md["language_gate"] = sp_["gate_name"]
    md["template_id"] = sp_["style"]
    md["style"] = {"verbosity": sp_["verbosity"], "voice": "first_person" if sp_["fp"] else "third_person",
                   "career_ranges": sp_["words"], "mixed_fi": bool(sp_["fi_lines"]),
                   "low_fit": "implicit" if sp_["implicit_low"] else "explicit"}
    md["schedule_type"] = sp_["sched_type"]
    md["location_kind"] = sp_["loc_kind"]
    if sp_["mixed"]:
        md["families"] = list(sp_["keys"])
    return md


def _axes(seed: int, n: int) -> dict:
    """Balanced, prefix-stable sequences for generated profiles (n = how many)."""
    ax = {
        "family": _axis(seed, "family", _w(_FAM_KEYS + ["mixed"], [5] * 12 + [6]), n),
        "wide": _axis(seed, "wide", [(True, 25), (False, 75)], n),
        "stage": _axis(seed, "stage", [((a, b), w) for a, b, w in _STAGES], n),
        "loc": _axis(seed, "loc", _LOC_KINDS, n),
        "lang": _axis(seed, "lang", _LANG_GATES, n),
        "sched": _axis(seed, "sched", _SCHED_TYPES, n),
        "style": _axis(seed, "style", _w(_STYLES), n),
        "verb": _axis(seed, "verb", _VERBOSITY, n),
        "fp": _axis(seed, "fp", [(True, 40), (False, 60)], n),
        "words": _axis(seed, "words", [("numeric", 60), ("words", 40)], n),
        "implicit": _axis(seed, "implicit", [(True, 30), (False, 70)], n),
        "fi": _axis(seed, "fi", [(True, 10), (False, 90)], n),
        "anchors": _axis(seed, "anchors", [(True, 85), (False, 15)], n),
        "gaps_on": _axis(seed, "gaps_on", [(True, 80), (False, 20)], n),
        "extras": _axis(seed, "extras", [(True, 35), (False, 65)], n),
    }
    ax["family"] = ["wide_open" if w else f for f, w in zip(ax["family"], ax["wide"])]
    return ax


def generate_profiles(seed: int = 7, count: int = 25) -> list[dict]:
    if not 1 <= count <= MAX_COUNT:
        raise ValueError(f"--count must be between 1 and {MAX_COUNT}")
    out = []
    for i, spec in enumerate(SPECS[:count], 1):
        rng = random.Random(f"{seed}:{i}")
        out.append({"profile_id": f"syn-{i:02d}", "metadata": _metadata(spec),
                    "rubric_markdown": _render(spec, rng)})
    if count > len(SPECS):
        ax = _axes(seed, count - len(SPECS))
        for i in range(FIRST_GENERATED, count + 1):
            gs = _build_spec(seed, i, ax)
            out.append({"profile_id": f"syn-{i:02d}", "metadata": _gen_metadata(gs),
                        "rubric_markdown": _render_gen(gs, random.Random(f"{seed}:{i}:render"))})
    return out


def load_profiles(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate fictional early-career candidate rubrics (deterministic, seeded).",
        epilog="Example: python training/synthetic_profiles.py --out profiles.jsonl --seed 7 --count 200",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output profiles.jsonl path.")
    ap.add_argument("--seed", type=int, default=7, help="Seed for phrasing/ordering variation (default 7).")
    ap.add_argument("--count", type=int, default=25, help="Number of profiles (default 25; 26+ are generated combinatorially, e.g. 200).")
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
