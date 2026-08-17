from flask import Flask, redirect, render_template, request, url_for
from flask_sqlalchemy import SQLAlchemy
import joblib
import io
import pandas as pd

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///messages.db'
db = SQLAlchemy(app)

model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Database model for logged messages
class MessageLog(db.Model):
  id = db.Column(db.Integer, primary_key=True)
  text = db.Column(db.String(500), nullable=False)
  prediction = db.Column(db.String(10), nullable=False)  # 'Spam' or 'Ham'
  probability = db.Column(db.Float, nullable=False)


# with app.app_context():
#   db.create_all()

@app.route('/', methods=['GET', 'POST'])
def dashboard():
  if request.method == 'POST':
    # Check if a file was uploaded
    if 'file' in request.files and request.files['file'].filename != '':
      file = request.files['file']
      try:
        # Read CSV file (assuming the message column is named 'message' or 'text')
        df = pd.read_csv(file)
        text_column = (
            'message'
            if 'message' in df.columns
            else ('text' if 'text' in df.columns else df.columns[0])
        )

        texts = df[text_column].astype(str).tolist()

        # Batch vectorization and prediction for efficiency
        X = vectorizer.transform(texts)
        probabilities = model.predict_proba(X)[:, 1]

        # Bulk insert logs
        for text, prob in zip(texts, probabilities):
          pred = 'Spam' if prob >= 0.3 else 'Ham'
          log = MessageLog(
              text=text, prediction=pred, probability=float(prob)
          )
          db.session.add(log)
        db.session.commit()
      except Exception as e:
        print(f'Error processing CSV: {e}')

    # Single message input handling
    elif request.form.get('message'):
      text = request.form.get('message')
      X = vectorizer.transform([text])
      prob = model.predict_proba(X)[0][1]
      pred = 'Spam' if prob >= 0.3 else 'Ham'

      log = MessageLog(text=text, prediction=pred, probability=float(prob))
      db.session.add(log)
      db.session.commit()

    return redirect(url_for('dashboard'))

  total_messages = MessageLog.query.count()
  spam_count = MessageLog.query.filter_by(prediction='Spam').count()
  ham_count = MessageLog.query.filter_by(prediction='Ham').count()
  spam_percentage = (
      (spam_count / total_messages * 100) if total_messages > 0 else 0
  )

  messages = MessageLog.query.order_by(MessageLog.id.desc()).all()

  return render_template(
      'dashboard.html',
      messages=messages,
      total=total_messages,
      spam_count=spam_count,
      ham_count=ham_count,
      spam_percentage=round(spam_percentage, 1),
  )

if __name__ == '__main__':
  app.run(debug=True)