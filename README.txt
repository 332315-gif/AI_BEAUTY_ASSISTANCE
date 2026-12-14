AI BEAUTY ASSISTANT — CLASSROOM PROTOTYPE

FOLDER CONTENTS
- app.py: Streamlit application.
- data.csv: 48 synthetic makeup-technique examples.
- requirements.txt: Python packages needed by the app.
- PROJECT_NOTES.txt: Summary of the project details and presentation work gathered from prior conversations.

IMPORTANT FILE-NAME NOTE
This version of app.py loads data.csv from the same folder. Keep the filename exactly as data.csv. An older troubleshooting conversation mentioned tickets.csv, but that is not the dataset used by this recovered version.

WHAT THE APP DOES
- Accepts a written description of a makeup technique question.
- Optionally accepts a JPG, JPEG, PNG, or WEBP photo and displays a preview.
- Uses TF-IDF text features and Logistic Regression to classify the written description into a makeup-technique category.
- Displays practical learning tips and a YouTube tutorial search link for the predicted category.
- Shows held-out test results for the small synthetic dataset.

PHOTO LIMITATION
The uploaded photo is previewed and basic brightness/color variation are calculated. The app does NOT visually recognize makeup techniques or analyze makeup application in the photo. The AI classification uses the written description only.

INSTALL AND RUN (WINDOWS / THONNY)
1. Keep app.py, data.csv, and requirements.txt together in this folder.
2. In Thonny, open Tools > Open system shell.
3. Install the packages:
   python -m pip install -r "FULL_PATH_TO_THIS_FOLDER/requirements.txt"
4. Start the app:
   python -m streamlit run "FULL_PATH_TO_THIS_FOLDER/app.py"
5. Open the local address printed in the shell, usually http://localhost:8501.

DATA NOTE
The 48 CSV examples are synthetic classroom practice data, with six categories and eight examples per category. They are not real customer information and do not prove real-world performance or customer demand.
