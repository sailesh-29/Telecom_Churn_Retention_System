PRICING_KEYWORDS = ["charge", "monthly", "fee", "bill", "cost", "price", "amount"]
CONTRACT_KEYWORDS = ["contract", "tenure", "term", "subscription", "plan"]
SUPPORT_KEYWORDS = ["complaint", "call", "support", "service", "issue", "ticket"]
USAGE_KEYWORDS = ["usage", "data", "internet", "gb", "bandwidth", "minutes"]
LOYALTY_KEYWORDS = ["tenure", "months", "years", "duration", "age", "since"]

def get_recommendations(top_features: list[str], churn_probability: float) -> list[dict]:
    recommendations = []
    features_lower = [f.lower() for f in top_features]

    for f in features_lower:
        if any(k in f for k in PRICING_KEYWORDS):
            recommendations.append({
                "icon": "💰",
                "title": "Offer Discount Plan",
                "description": "Customer is sensitive to pricing. Offer a 15–20% discount or a special bundle plan to reduce monthly charges.",
                "priority": "High",
                "trigger": f,
            })
        elif any(k in f for k in CONTRACT_KEYWORDS):
            recommendations.append({
                "icon": "📋",
                "title": "Long-Term Contract Incentive",
                "description": "Propose an annual or 2-year contract with a locked-in rate and bonus perks (e.g., free months).",
                "priority": "High",
                "trigger": f,
            })
        elif any(k in f for k in SUPPORT_KEYWORDS):
            recommendations.append({
                "icon": "🎧",
                "title": "Assign Priority Support",
                "description": "Escalate customer to a dedicated support agent. Proactively resolve open issues within 24 hours.",
                "priority": "Medium",
                "trigger": f,
            })
        elif any(k in f for k in USAGE_KEYWORDS):
            recommendations.append({
                "icon": "📶",
                "title": "Personalized Data Plan",
                "description": "Analyze usage patterns and offer a tailored plan that better fits the customer's actual consumption.",
                "priority": "Medium",
                "trigger": f,
            })
        elif any(k in f for k in LOYALTY_KEYWORDS):
            recommendations.append({
                "icon": "🎁",
                "title": "Loyalty Bonus Offer",
                "description": "Reward the customer for their tenure with loyalty points, a free month, or an upgrade.",
                "priority": "Low",
                "trigger": f,
            })

    if not recommendations:
        recommendations.append({
            "icon": "📞",
            "title": "Personal Outreach Campaign",
            "description": "Assign a customer success manager to conduct a personal check-in call and understand pain points.",
            "priority": "Medium",
            "trigger": "general",
        })

    return recommendations[:3]
    