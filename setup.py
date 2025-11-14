"""
Setup script for BiomedParse package
"""
from setuptools import setup, find_packages
import os

# Read the contents of README file


def read_file(filename):
    filepath = os.path.join(os.path.dirname(__file__), filename)
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    return ''

# Read requirements from requirements.txt


def read_requirements(filename):
    filepath = os.path.join(os.path.dirname(__file__), filename)
    requirements = []
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                # Skip comments, empty lines, and git URLs
                if line and not line.startswith('#') and not line.startswith('git+'):
                    requirements.append(line)
    return requirements


# Core dependencies (excluding PyTorch and heavy dependencies)
install_requires = [
    'pillow==9.4.0',
    'opencv-python==4.8.1.78',
    'pyyaml>=6.0.1',
    'json_tricks>=3.17.3',
    'yacs>=0.1.8',
    'scikit-learn>=1.3.1',
    'pandas>=2.0.3',
    'timm>=0.4.12',
    'numpy>=1.26.4',
    'einops>=0.8.0',
    'fvcore>=0.1.5.post20221221',
    'transformers>=4.34.0',
    'sentencepiece>=0.1.99',
    'ftfy>=6.1.1',
    'regex>=2023.10.3',
    'nltk>=3.8.1',
    'pycocotools>=2.0.7',
    'pyarrow>=13.0.0',
    'shapely>=1.8.0',
    'scikit-image>=0.21.0',
    'kornia>=0.7.0',
    'gradio>=3.42.0',
    'open-clip-torch>=2.26.1',
]

# Optional dependencies for development and advanced features
extras_require = {
    'dev': [
        'pytest>=7.0.0',
        'black>=22.0.0',
        'flake8>=4.0.0',
        'jupyter>=1.0.0',
        'ipywidgets>=8.0.0',
    ],
    'full': [
        'mpi4py>=3.1.5',
        'vision-datasets>=0.2.2',
        'cython>=3.0.2',
        'diffdist>=0.1',
        'cityscapesscripts>=2.2.2',
        'mup>=1.0.0',
        'accelerate>=0.23.0',
        'deepspeed>=0.10.3',
        'wandb>=0.15.12',
        'infinibatch>=0.1.1',
    ],
    'medical': [
        'nibabel>=5.0.0',
        'SimpleITK>=2.2.0',
        'pydicom>=2.3.0',
    ],
}

# Add 'all' option to install everything
extras_require['all'] = list(set(sum(extras_require.values(), [])))

setup(
    name='biomedparse',
    version='1.0.0',
    author='Microsoft Research',
    author_email='',
    description='A Foundation Model for Joint Segmentation, Detection, and Recognition of Biomedical Objects',
    long_description=read_file('biomedparse/README.md'),
    long_description_content_type='text/markdown',
    url='https://github.com/microsoft/BiomedParse',
    packages=find_packages(include=['biomedparse', 'biomedparse.*']),
    package_data={
        'biomedparse': [
            'configs/*.yaml',
            'assets/**/*',
            'inference_utils/*.json',
            'inference_utils/*.py',
        ],
    },
    include_package_data=True,
    install_requires=install_requires,
    extras_require=extras_require,
    python_requires='>=3.9',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Intended Audience :: Developers',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Scientific/Engineering :: Medical Science Apps.',
        'Topic :: Scientific/Engineering :: Image Recognition',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
    keywords='biomedical image segmentation detection recognition medical imaging',
    project_urls={
        'Paper': 'https://aka.ms/biomedparse-paper',
        'Demo': 'https://microsoft.github.io/BiomedParse/',
        'Model': 'https://huggingface.co/microsoft/BiomedParse',
        'Data': 'https://huggingface.co/datasets/microsoft/BiomedParseData',
    },
    zip_safe=False,
    entry_points={
        'console_scripts': [
            # Add command-line scripts here if needed
            # 'biomedparse-inference=biomedparse.inference_utils.inference:main',
        ],
    },
)
