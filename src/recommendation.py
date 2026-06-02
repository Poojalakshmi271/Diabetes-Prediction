def get_recommendations(glucose,bmi,age):

    advice = []

    if glucose > 125:
        advice.append("Reduce sugar intake and monitor glucose regularly")

    if bmi > 30:
        advice.append("Maintain healthy weight and follow balanced diet")

    if age > 40:
        advice.append("Regular health checkups recommended")

    advice.append("Exercise at least 30 minutes daily")
    advice.append("Eat more fruits and vegetables")

    return advice