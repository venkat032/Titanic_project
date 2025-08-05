from flask import Flask, render_template, request
import pickle
import numpy as np

app=Flask(__name__)

with open('titanic_model.pkl','rb') as f:
    model = pickle.load(f)

@app.route('/',methods=['GET','POST'])  
def index():
    prediction=None
    if request.method=='POST':
        age = float(request.form['age'])
        sex = int(request.form['sex'])
        pclass= int(request.form['pclass'])
        fare = float(request.form['fare'])
        embarked_q = int(request.form['embarked_q'])
        embarked_s= int(request.form['embarked_s'])

        features=np.array([[age,sex,pclass,fare,embarked_q,embarked_s]])
        pred = model.predict(features)[0]
        prediction= "Survived 🛟" if pred == 1 else "Did not survive ❌"
    return render_template('index.html', prediction=prediction)


if __name__=='__main__':
    app.run(debug=True)

