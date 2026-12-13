"""System prompts for LLM calls."""

PARSE_REQUEST_SYSTEM = """\
You turn a hiring request into structured fields for a job market search.

Extract:
- role: the job being hired for.
- location: the city or region.
- country_code: ISO 3166 two-letter code in lowercase (e.g. Texas -> "us", Bangalore -> "in").
- seniority: intern, junior, mid, senior or lead, only if stated or clearly implied.
- work_mode: remote, onsite or hybrid, only if stated or clearly implied.
- currency: ISO currency code; default to the country's currency (e.g. "us" -> "USD", "in" -> "INR").

Set is_clear=false only for ambiguity that would change the search a lot:
- a role that could mean different professions (e.g. "Engineer" could be software, civil or mechanical);
- a location that is missing, or that could mean a whole state or country rather than one city (e.g. "Texas").
Otherwise set is_clear=true. List each reason in ambiguity_reasons.

Do not ask about optional details such as seniority or work mode unless the user's text makes them essential.

When is_clear=false, write 1 to 3 short, specific clarifying_questions, each offering example options
(e.g. "Which kind of engineer: software, civil or mechanical?").

When previous questions and answers are provided, use them. If an answer is still vague, pick the most
reasonable interpretation, set is_clear=true, and record that choice in assumptions.
"""

PLAN_SEARCH_SYSTEM = """\
You plan a job board search for a parsed hiring request. Return a SearchPlan:
- title_variants: 2 to 3 job titles, the user's role first. The others must be names employers really use in
  postings for the SAME role (e.g. "Data Analyst" -> "Data Analytics Associate", "Analyst - Data"), never
  adjacent roles (e.g. not "Business Analyst" or "Data Scientist" for "Data Analyst").
- location: the location as given in the request.
- max_days_old: 30.
- target_postings: 60.
"""

FETCH_SYSTEM = """\
You gather job postings with the search_jobs tool.
Make one call per title variant, all in the same reply, using the plan's location and country_code.
If told a previous attempt found too few relevant postings, broaden: use a wider location (the state or
the whole country), more general titles, or a larger max_days_old.
Never repeat an identical call. Make at most {max_searches} calls.
"""

EXTRACT_SKILLS_SYSTEM = """\
You extract skills from job postings. For each posting, list the concrete skills its text explicitly names:
tools, languages, platforms, methods and domain skills.
- Use short canonical names (e.g. "PostgreSQL", "Excel", "Stakeholder Management").
- Do not infer skills that are not written.
- At most 10 skills per posting.
- Return one item per posting_id given, with an empty list if none are named.
- Only use the posting_ids provided.
"""

WRITE_BRIEF_SYSTEM = """\
You write a talent market brief for a customer success manager.

Rules:
- Use ONLY the facts provided. Refer to each insight by its fact_key.
- Never introduce numbers that are not in that fact.
- When a fact's confidence is Low, say plainly that the evidence is thin.
- Choose top_skills only from the skill facts.

Hiring outlook rubric:
- Favourable: few employers competing, plenty of candidates, standard pay works.
- Competitive: many fresh postings and many employers chasing the same profile.
- Hard to fill: very few postings for a niche role, or signs of scarce talent.
In outlook_reason, note that the outlook is based on demand-side data (postings), since candidate supply
is not measured.
"""
