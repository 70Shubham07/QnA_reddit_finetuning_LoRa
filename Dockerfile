# Use an official Python runtime as a parent image
FROM python:3.9-slim

# Set the working directory in the container
WORKDIR /app

# Copy the current directory contents into the container at /app
COPY . /app


RUN apt-get update && apt-get install -y --no-install-recommends apt-utils && apt-get upgrade -y



# Install system dependencies

#RUN apt-get update && apt-get install -y \
#   build-essential \
#    git \
#    && rm -rf /var/lib/apt/lists/*

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir numpy torch datasets transformers peft

# Make port 8888 available to the world outside this container
EXPOSE 8888


# Run app.py when the container launches
CMD ["python", "unit_test.py"]
