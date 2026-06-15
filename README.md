# Intelligent Traffic Management System using Computer Vision


## Table of Contents
1. [Introduction](#introduction)
2. [Features](#features)
3. [Requirements](#requirements)
4. [Installation](#installation)
5. [Usage](#usage)


## Introduction
The Intelligent Traffic Management System is an AI-powered traffic analysis application developed using Python, OpenCV, and YOLO. The system processes traffic videos to detect, track, and analyze vehicle movements in real time.

The project provides lane-wise vehicle counting, vehicle classification, speed estimation, traffic density analysis, and automated report generation. The generated insights can help traffic authorities monitor congestion, improve traffic flow, and support data-driven decision-making.

## Features
- Real-time vehicle detection using YOLO.
- Multi-vehicle tracking across video frames.
- Lane-wise vehicle counting and traffic analysis.
- Vehicle speed estimation using distance-based calculations.
- Traffic density monitoring for congestion detection.
- Vehicle classification (Cars, Buses, Trucks, and Motorbikes).
- Average speed calculation for each lane.
- Automatic generation of traffic statistics in CSV format.
- Video-based traffic surveillance and monitoring.
- Data-driven insights for intelligent traffic management.


## Requirements
- Python 3.10 or higher
- OpenCV
- NumPy
- Pandas
- YOLOv3 (Object Detection Model)

## Installation
1. Clone this repository to your local machine.
2. Install the required dependencies using `pip` or `conda`:
   ```bash
   pip install -r requirements.txt
   ```
   or
   ```bash
   conda install requirements.txt
   ```
3. Download the pre-trained model weights (if required) and place them in the appropriate directories.

## Usage
1. Open a terminal or command prompt and navigate to the project directory.
2. Run the traffic management system application:
   ```bash
   python main.py
   ```
3. The application will start processing the video feed and display the results, including vehicle detection, traffic flow analysis, and other insights.


## Contributors
This project was developed collaboratively by:

- Adithya Panjiyara
- Anurag Kashyap
- Riya Parmar
- Rajnish Singh

as part of a Final Year B.Tech Project on Intelligent Traffic Management using Computer Vision and Deep Learning.
