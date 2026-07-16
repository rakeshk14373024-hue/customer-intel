from flask import Flask, render_template, jsonify, request
import json
import os
from datetime import datetime

app = Flask(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

# ─── Data Loaders ───────────────────────────────────────────────────────────

def load_json(filename):
    path = os.path.join(DATA_DIR, filename)
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        return {}

def save_json(filename, data):
    path = os.path.join(DATA_DIR, filename)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def get_all_data(account_id):
    crm = load_json('crm_data.json').get(account_id, {})
    support = load_json('support_tickets.json').get(account_id, [])
    comms = load_json('communications.json').get(account_id, {})
    followup = load_json('followup_history.json').get(account_id, [])
    usage = load_json('product_usage.json').get(account_id, {})
    return crm, support, comms, followup, usage

# ─── AI Summary (Rule-Based Fallback) ───────────────────────────────────────

def generate_ai_summary(account_id, crm, support, usage):
    """Generate AI summary. Tries OpenAI first, falls back to rule-based logic."""

    # Try OpenAI if API key is available
    api_key = os.environ.get('OPENAI_API_KEY')
    if api_key:
        try:
            import openai
            openai.api_key = api_key
            prompt = f"""
You are a Customer Success AI. Given the following data, write a 3-sentence executive summary of this customer's situation. Be specific, data-driven, and actionable.

Company: {crm.get('company')}
Plan: {crm.get('plan')} | MRR: ${crm.get('mrr')} | Health Score: {crm.get('health_score')}/100
Seats: {usage.get('seats_used', crm.get('seats_used'))}/{crm.get('seats_total')} used
Contract Ends: {crm.get('contract_end')} | Deal Stage: {crm.get('deal_stage')}
Open Support Tickets: {len([t for t in support if t['status'] != 'resolved'])}
DAU: {usage.get('dau')} | Logins/Month: {usage.get('logins_per_month')} | API Calls/Month: {usage.get('api_calls_per_month')}
Features Unused: {', '.join(usage.get('features_unused', [])[:3])}
Notes: {crm.get('notes')}

Write the executive summary now:
"""
            response = openai.ChatCompletion.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"OpenAI API error: {e}. Falling back to rule-based summary.")

    # ── Rule-Based Fallback ──────────────────────────────────────────────────
    urgency = crm.get('urgency', 'medium')
    company = crm.get('company', 'This account')
    plan = crm.get('plan', 'Unknown')
    mrr = crm.get('mrr', 0)
    health = crm.get('health_score', 50)
    seats_used = crm.get('seats_used', 0)
    seats_total = crm.get('seats_total', 1)
    contract_end = crm.get('contract_end', 'N/A')
    dau = usage.get('dau', 0)
    open_tickets = [t for t in support if t.get('status') != 'resolved']

    summaries = {
        'critical': (
            f"{company} is a {plan} account generating ${mrr:,}/month MRR and is facing critical churn risk ahead of their {contract_end} renewal. "
            f"Product adoption is dangerously low with only {seats_used} of {seats_total} seats active ({int(seats_used/seats_total*100)}% utilization) and just {dau} daily active users. "
            f"Immediate intervention is required — the team has {len(open_tickets)} open support issue(s) and the account health score has fallen to {health}/100."
        ),
        'high': (
            f"{company} is a {plan} account generating ${mrr:,}/month MRR with a health score of {health}/100, indicating meaningful renewal risk ahead of {contract_end}. "
            f"There are {len(open_tickets)} open support ticket(s) that are directly affecting the team's ability to use the platform, most notably around core functionality. "
            f"With {seats_used}/{seats_total} seats active and a solid core usage base, resolving these blockers quickly could stabilize the account and strengthen the renewal conversation."
        ),
        'medium': (
            f"{company} is one of the healthiest accounts on the {plan} plan, with {seats_used}/{seats_total} seats in use ({int(seats_used/seats_total*100)}% utilization) and strong engagement at {dau} DAU. "
            f"The account is generating ${mrr:,}/month MRR and is showing clear signs of growth, making it an excellent upsell candidate before the {contract_end} renewal. "
            f"The primary focus should be on capitalizing on this momentum and presenting an upgrade path that aligns with their expansion goals."
        ),
        'low': (
            f"{company} is a stable account on the {plan} plan, generating ${mrr:,}/month MRR with a healthy score of {health}/100. "
            f"Seat utilization stands at {int(seats_used/seats_total*100)}% with {dau} daily active users, indicating consistent engagement with the platform. "
            f"The renewal in {contract_end} looks positive, and there may be light upsell opportunities worth exploring in the coming months."
        )
    }
    return summaries.get(urgency, summaries['medium'])


def generate_risks_opportunities(account_id, crm, support, usage):
    """Generate risks and opportunities from data."""
    risks = []
    opportunities = []
    signals = []

    urgency = crm.get('urgency')
    health = crm.get('health_score', 50)
    seats_used = crm.get('seats_used', 0)
    seats_total = crm.get('seats_total', 1)
    seat_pct = int(seats_used / seats_total * 100) if seats_total else 0
    open_tickets = [t for t in support if t.get('status') != 'resolved']
    critical_tickets = [t for t in open_tickets if t.get('priority') == 'critical']
    features_unused = usage.get('features_unused', [])
    dau = usage.get('dau', 0)

    # Risks
    if health < 40:
        risks.append(f"Critical health score of {health}/100 — account is at severe churn risk")
    elif health < 65:
        risks.append(f"Health score of {health}/100 is below healthy threshold (70+)")

    if critical_tickets:
        for t in critical_tickets:
            risks.append(f"Critical ticket open: \"{t['subject']}\" — blocking platform usage")

    if seat_pct < 40:
        risks.append(f"Only {seat_pct}% of seats active ({seats_used}/{seats_total}) — low adoption across team")

    if len(open_tickets) > 0 and urgency in ['critical', 'high']:
        risks.append(f"{len(open_tickets)} unresolved support ticket(s) creating negative experience")

    # Opportunities
    if seat_pct > 90:
        opportunities.append(f"Seat utilization at {seat_pct}% — immediate upsell opportunity to add seats or upgrade plan")

    if urgency == 'medium' and health > 80:
        opportunities.append("High health score and engagement — ideal moment for an expansion or upsell conversation")

    if len(features_unused) > 5:
        opportunities.append(f"{len(features_unused)} platform features unused — training or feature adoption campaign could increase stickiness")

    if usage.get('api_calls_per_month', 0) > 30000:
        opportunities.append("Heavy API usage — potential candidate for API-focused enterprise tier or dedicated support")

    # Key Signals
    signals.append({"label": "Health Score", "value": f"{health}/100", "status": "danger" if health < 50 else ("warning" if health < 70 else "success")})
    signals.append({"label": "Seat Utilization", "value": f"{seat_pct}%", "status": "danger" if seat_pct < 40 else ("warning" if seat_pct < 75 else "success")})
    signals.append({"label": "Open Tickets", "value": str(len(open_tickets)), "status": "danger" if len(critical_tickets) > 0 else ("warning" if len(open_tickets) > 1 else "success")})
    signals.append({"label": "DAU", "value": str(dau), "status": "success" if dau > 20 else ("warning" if dau > 5 else "danger")})
    signals.append({"label": "MRR", "value": f"${crm.get('mrr', 0):,}", "status": "success"})
    signals.append({"label": "Renewal Date", "value": crm.get('contract_end', 'N/A'), "status": "danger" if urgency == 'critical' else "warning"})

    return risks, opportunities, signals


def generate_next_best_action(account_id, crm, support, usage):
    """Generate Next Best Action recommendation."""
    urgency = crm.get('urgency')
    company = crm.get('company')
    contact = crm.get('contact')
    open_tickets = [t for t in support if t.get('status') != 'resolved']
    critical_tickets = [t for t in open_tickets if t.get('priority') == 'critical']

    actions = {
        'critical': {
            'urgency': 'Critical',
            'color': 'danger',
            'action': f"Schedule an emergency rescue call with {contact} within 24 hours. "
                      f"Come prepared with: (1) resolution timeline for the HIPAA/compliance documents, "
                      f"(2) a personalized training plan for all {crm.get('seats_total')} seat holders, "
                      f"(3) a renewal offer with flexible terms to buy goodwill. "
                      f"Involve your VP of CS and do not let this account go dark."
        },
        'high': {
            'urgency': 'High',
            'color': 'warning',
            'action': f"Schedule a technical escalation call with {contact} this week and bring your engineering lead. "
                      f"{'Prioritize resolving the critical SSO bug — this is blocking ' + str(crm.get('seats_used', 0)) + ' users daily. ' if critical_tickets else ''}"
                      f"Simultaneously prepare a renewal offer that includes an improved SLA and API limit increase to address their stated concerns. "
                      f"A smooth renewal depends entirely on fixing technical blockers first."
        },
        'medium': {
            'urgency': 'Medium',
            'color': 'info',
            'action': f"Send {contact} a personalized Enterprise upgrade proposal by end of week. "
                      f"Highlight the seat expansion options, advanced reporting, and dedicated API support. "
                      f"Include an ROI analysis showing 3x value uplift vs their current Growth plan. "
                      f"Strike while engagement is high — their team is actively using the platform daily."
        },
        'low': {
            'urgency': 'Low',
            'color': 'success',
            'action': f"Check in with {contact} next month with a personalized usage report and product update. "
                      f"Explore light upsell opportunities and ask for a referral or case study given their positive experience. "
                      f"Ensure renewal conversations begin at least 60 days before contract end."
        }
    }
    return actions.get(urgency, actions['medium'])


# ─── Routes ─────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    crm_all = load_json('crm_data.json')
    usage_all = load_json('product_usage.json')
    tickets_all = load_json('support_tickets.json')

    accounts = []
    for aid, crm in crm_all.items():
        usage = usage_all.get(aid, {})
        tickets = tickets_all.get(aid, [])
        open_tickets = [t for t in tickets if t.get('status') != 'resolved']
        accounts.append({
            'id': aid,
            'company': crm.get('company'),
            'contact': crm.get('contact'),
            'plan': crm.get('plan'),
            'industry': crm.get('industry'),
            'mrr': crm.get('mrr'),
            'health_score': crm.get('health_score'),
            'seats_used': crm.get('seats_used'),
            'seats_total': crm.get('seats_total'),
            'seat_pct': int(crm.get('seats_used', 0) / crm.get('seats_total', 1) * 100),
            'contract_end': crm.get('contract_end'),
            'deal_stage': crm.get('deal_stage'),
            'urgency': crm.get('urgency'),
            'dau': usage.get('dau', 0),
            'logins': usage.get('logins_per_month', 0),
            'api_calls': usage.get('api_calls_per_month', 0),
            'avg_session': usage.get('avg_session_min', 0),
            'open_tickets': len(open_tickets),
        })

    return render_template('index.html', accounts=accounts)


@app.route('/account/<account_id>')
def account(account_id):
    crm, support, comms, followup, usage = get_all_data(account_id)
    if not crm:
        return "Account not found", 404

    ai_summary = generate_ai_summary(account_id, crm, support, usage)
    risks, opportunities, signals = generate_risks_opportunities(account_id, crm, support, usage)
    next_action = generate_next_best_action(account_id, crm, support, usage)

    return render_template('account.html',
        account_id=account_id,
        crm=crm,
        support=support,
        comms=comms,
        followup=followup,
        usage=usage,
        ai_summary=ai_summary,
        risks=risks,
        opportunities=opportunities,
        signals=signals,
        next_action=next_action
    )


@app.route('/api/account/<account_id>/log-followup', methods=['POST'])
def log_followup(account_id):
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided'}), 400

    followup_all = load_json('followup_history.json')
    if account_id not in followup_all:
        followup_all[account_id] = []

    new_entry = {
        'id': f"fu-{account_id[:2]}-{len(followup_all[account_id])+1:02d}",
        'date': datetime.now().strftime('%Y-%m-%d'),
        'type': data.get('type', 'Note'),
        'owner': data.get('owner', 'Team Member'),
        'subject': data.get('subject', ''),
        'outcome': data.get('outcome', ''),
        'next_step': data.get('next_step', ''),
        'urgency': data.get('urgency', 'medium')
    }

    followup_all[account_id].insert(0, new_entry)
    save_json('followup_history.json', followup_all)

    return jsonify({'success': True, 'entry': new_entry})


@app.route('/api/account/<account_id>/log-action', methods=['POST'])
def log_action(account_id):
    data = request.get_json()
    action_type = data.get('action', 'Action')

    followup_all = load_json('followup_history.json')
    if account_id not in followup_all:
        followup_all[account_id] = []

    action_map = {
        'Schedule Call': ('Call', f'Scheduled a call with the account team', 'Confirm time slot with customer'),
        'Send Email': ('Email', f'Sent a follow-up email to customer', 'Monitor reply within 48 hours'),
        'Send Proposal': ('Email', f'Sent upgrade/renewal proposal to customer', 'Follow up in 3 business days if no response'),
        'Book Demo': ('Call', f'Booked a product demo for the account', 'Prepare demo environment and talking points'),
        'Offer Training': ('Training', f'Offered and logged a training session', 'Send training materials and confirm attendance'),
        'Log Note': ('Note', data.get('note', 'Quick note logged via action button'), '—'),
    }

    info = action_map.get(action_type, ('Note', action_type, '—'))
    new_entry = {
        'id': f"fu-{account_id[:2]}-action-{len(followup_all[account_id])+1}",
        'date': datetime.now().strftime('%Y-%m-%d'),
        'type': info[0],
        'owner': data.get('owner', 'Team'),
        'subject': f"[Quick Action] {action_type}",
        'outcome': info[1],
        'next_step': info[2],
        'urgency': 'medium'
    }

    followup_all[account_id].insert(0, new_entry)
    save_json('followup_history.json', followup_all)

    return jsonify({'success': True, 'entry': new_entry, 'message': f'✅ {action_type} logged successfully!'})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
