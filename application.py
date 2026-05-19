from flask import Flask,render_template,request
import pickle
import numpy as np

application = Flask(__name__)

app = application


ridge_model = pickle.load(open('models/ridge.pkl','rb'))
scaler = pickle.load(open('models/scaler.pkl','rb'))


@app.route("/")
def home():
    return render_template('index.html')


@app.route('/predictdata',methods=['POST'])
def predict_data():

    Temperature=float(request.form.get('Temperature'))
    RH=float(request.form.get('RH'))
    Ws=float(request.form.get('Ws'))
    Rain=float(request.form.get('Rain'))
    FFMC=float(request.form.get('FFMC'))
    DMC=float(request.form.get('DMC'))
    ISI=float(request.form.get('ISI'))
    Classes=float(request.form.get('Classes'))
    Region=float(request.form.get('Region'))

    new_data=scaler.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes,Region]])

    result=ridge_model.predict(new_data)

    return render_template('index.html',result=result[0])


if __name__ == "__main__":
    app.run(debug=True)