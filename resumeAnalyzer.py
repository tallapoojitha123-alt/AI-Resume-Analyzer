import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("AI Resume Analyzer")

# Input
resume = st.text_area("Paste Resume Text")
job = st.text_area("Paste Job Description")

if st.button("Analyze"):
    if resume and job:
        # Convert text to vectors
        tfidf = TfidfVectorizer()
        vectors = tfidf.fit_transform([resume, job])

        # Calculate similarity
        score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

        st.write("Match Score:", round(score * 100, 2), "%")

        # Simple suggestion
        if score > 0.7:
            st.success("Good Resume 👍")
        else:
            st.warning("Improve your resume by adding more skills ⚠️")
    else:
        st.write("Enter both fields")
