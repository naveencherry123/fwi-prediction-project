from flask import Flask,request,render_template
import pickle
import numpy as np

application=Flask(__name__)
app=application

# Load Ridge Model
ridge_model=pickle.load(open('models/ridge.pkl','rb'))

# Load Scaler
standard_scaler=pickle.load(open('models/scaler.pkl','rb'))


# Home Page
@app.route('/')
def home():
    return render_template('index.html')


# Prediction Route
@app.route('/predictdata',methods=['GET','POST'])
def predict_data():

    if request.method=='POST':

        Temperature=float(request.form.get('Temperature'))
        RH=float(request.form.get('RH'))
        Ws=float(request.form.get('Ws'))
        Rain=float(request.form.get('Rain'))
        FFMC=float(request.form.get('FFMC'))
        DMC=float(request.form.get('DMC'))
        ISI=float(request.form.get('ISI'))
        Classes=float(request.form.get('Classes'))
        Region=float(request.form.get('Region'))

        new_data_scaled=standard_scaler.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes,Region]])

        result=ridge_model.predict(new_data_scaled)

        return render_template('index.html',result=round(result[0],2))

    else:
        return render_template('index.html')


if __name__=="__main__":
    app.run(host="0.0.0.0")