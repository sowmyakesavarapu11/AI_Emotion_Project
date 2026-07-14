def generate_response(problem, emotion):
    if emotion.lower() == "confused":
        return """
        I understand you are confused.
        Tips:
        - Break the topic into small parts
        - Learn basic concepts first
        - Practice simple examples
        Next step:
        Try solving easier problems and improve step by step.
        """
    elif emotion.lower() == "frustrated":
        return """
        Don't worry. Learning takes time.
        Tips:
        - Take a short break
        - Revise the basics
        - Try one problem at a time
        Keep practicing.
        """
    elif emotion.lower() == "bored":
        return """
        Try making learning interesting.
        Tips:
        - Use videos
        - Try projects
        - Challenge yourself
        """
    else:
        return """
        You are doing well.
        Continue learning and practicing.
        """