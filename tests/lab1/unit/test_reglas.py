"""Verifica que la parte comun use solo NumPy (sin np.fft ni scipy)."""

import ast
from pathlib import Path

import pytest

import psi_lab.lab1

# modulos de la parte comun
MODULOS_COMUNES = ["_fft", "muestreo", "dft", "convolucion", "filtros"]

# carpeta donde esta instalado el paquete
CARPETA = Path(psi_lab.lab1.__file__).parent


def violaciones(codigo):
    """Lista de usos prohibidos (scipy o numpy.fft) encontrados en el codigo."""
    encontradas = []
    for nodo in ast.walk(ast.parse(codigo)):
        # import scipy / import numpy.fft
        if isinstance(nodo, ast.Import):
            for alias in nodo.names:
                if alias.name.startswith(("scipy", "numpy.fft")):
                    encontradas.append(alias.name)
        # from scipy ... / from numpy.fft ... / from numpy import fft
        elif isinstance(nodo, ast.ImportFrom):
            modulo = nodo.module or ""
            if modulo.startswith(("scipy", "numpy.fft")):
                encontradas.append(modulo)
            elif modulo == "numpy" and any(a.name == "fft" for a in nodo.names):
                encontradas.append("numpy.fft")
        # np.fft o numpy.fft como atributo
        elif (
            isinstance(nodo, ast.Attribute)
            and nodo.attr == "fft"
            and isinstance(nodo.value, ast.Name)
            and nodo.value.id in ("np", "numpy")
        ):
            encontradas.append(f"{nodo.value.id}.fft")
    return encontradas


@pytest.mark.parametrize(
    "codigo",
    [
        "import scipy",
        "import scipy.signal as ss",
        "from scipy import signal",
        "import numpy.fft",
        "from numpy.fft import fft",
        "from numpy import fft",
        "import numpy as np\ny = np.fft.fft([1, 2])",
        "import numpy\ny = numpy.fft.rfft([1, 2])",
    ],
)
def test_detecta_usos_prohibidos(codigo):
    assert violaciones(codigo)


@pytest.mark.parametrize(
    "codigo",
    [
        "import numpy as np\ny = np.convolve([1], [1])",
        "from psi_lab.lab1._fft import fft\ny = fft([1, 2])",
        "def fft(x):\n    return x",
    ],
)
def test_acepta_codigo_permitido(codigo):
    assert violaciones(codigo) == []


@pytest.mark.parametrize("nombre", MODULOS_COMUNES)
def test_parte_comun_sin_fft_ni_scipy(nombre):
    archivo = CARPETA / f"{nombre}.py"
    # el modulo se agrega en su parte del laboratorio
    if not archivo.exists():
        pytest.skip(f"{nombre}.py aun no existe")
    assert violaciones(archivo.read_text(encoding="utf-8")) == []
