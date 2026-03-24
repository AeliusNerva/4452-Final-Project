## Setup
### Dependencies
* Swig
  * For windows, open powershell and run `winget install swig`
  * For linux, install through your chosen package manager ex: `sudo apt-get swig`
* C++ Build Tools (**WINDOWS ONLY**)
  * Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
* Python dependencies
  * We are currently using the following libraries: setuptools, shapely, numpy, matplotlib, opencv-python, Pillow, ipykernel
  * Install all python dependencies: `pip install setuptools shapely numpy matplotlib opencv-python Pillow ipykernel`
### Compile devkit
Once all the above dependencies have been installed, navagate to the `/DOTA_devkit` directory and run:
```bash
swig -c++ -python polyiou.i
python setup.py build_ext --inplace
```
### Download images and labels
* Download from google drive: https://drive.google.com/drive/folders/1YdCLTnddQNJOMNupbrr1paw48I2vBFoA?usp=sharing
* Unzip the file and place the `DOTA_IMGs` folder into the project folder.

You should now be able to run the cells in the `project.ipynb` and it will show an image from the dataset with bounding boxes drawn around the objects.
