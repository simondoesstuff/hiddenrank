"""Exercise Figure 3 in a real Jupyter kernel through testbook."""

from collections.abc import Iterator
import json
from pathlib import Path

import nbformat
import numpy as np
import pytest
from scipy.integrate import quad
from testbook import testbook
from testbook.client import TestbookNotebookClient
from testbook.exceptions import TestbookRuntimeError

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'src' / 'notebooks' / 'figure3_cde.ipynb'
TEST_SIZE, TEST_TRIALS = 512, 4


@pytest.fixture(scope='module')
def export_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp('figure3') / 'artifacts'


@pytest.fixture(scope='module')
def notebook(export_directory: Path) -> Iterator[TestbookNotebookClient]:
    """Override notebook scale before allocation; keep production settings intact."""
    with testbook(NOTEBOOK, execute=slice('imports', 'parameters'), timeout=180,
                  resources={'metadata': {'path': str(NOTEBOOK.parent)}}) as tb:
        assert tb.value('str(ROOT)') == str(ROOT)
        remote_path = tb.ref('Path')
        with (tb.patch('__main__.size', new=TEST_SIZE),
              tb.patch('__main__.trials', new=TEST_TRIALS),
              tb.patch('__main__.ROOT', new=remote_path(str(export_directory.parent))),
              tb.patch('__main__.output', new=remote_path(str(export_directory)))):
            tb.execute_cell(slice('dynamics', 'export'))
            yield tb


def test_factored_network_matches_dense_connectivity(notebook):
    rng = np.random.default_rng(5)
    m, n = rng.normal(size=(2, 12))
    chi = rng.normal(size=(12, 12))/np.sqrt(12)
    x, drive = rng.normal(size=(2, 3, 12))
    asarray = notebook.ref('jnp').asarray
    network = notebook.ref('Network')(asarray(m.tolist()), asarray(n.tolist()),
                                      asarray(chi.tolist()), .8)
    actual = network.derivative(asarray(x.tolist()), asarray(drive.tolist())).tolist()
    expected = -x + np.tanh(x) @ (.8*chi+np.outer(m, n)/12).T + drive
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_integrator_matches_scalar_decay_and_input_switch(notebook):
    jnp = notebook.ref('jnp')
    network = notebook.ref('Network')(jnp.zeros(4), jnp.zeros(4), jnp.zeros((4, 4)), 0.)
    gate = jnp.asarray([1.]*10 + [0.]*10)
    states = np.asarray(notebook.ref('simulate')(network, jnp.ones((2, 4)), gate, .1).tolist())
    times = np.arange(21)*.1
    expected = np.where(times <= 1, 1-np.exp(-times), (1-np.exp(-1))*np.exp(-(times-1)))
    np.testing.assert_allclose(states[0, :, 0], expected, atol=5e-7)


@pytest.mark.parametrize('g', [.1, .8])
def test_theory_satisfies_independent_gaussian_integrals(g, notebook):
    theory = notebook.ref('stationary')(g=g)
    kappa, variance, readout = theory.kappa.resolve(), theory.variance.resolve(), theory.readout.resolve()

    def expectation(fn):
        return quad(lambda z: fn(z)*np.exp(-z*z/2)/np.sqrt(2*np.pi), -10, 10)[0]

    gain = expectation(lambda z: 1-np.tanh(np.sqrt(variance)*z)**2)
    phi2 = expectation(lambda z: np.tanh(np.sqrt(variance)*z)**2)
    assert kappa == pytest.approx(4*gain, abs=2e-6)
    assert variance == pytest.approx(g**2*phi2+4*(1+kappa**2), abs=2e-6)
    assert readout == pytest.approx(4*kappa*gain, abs=3e-6)


@pytest.mark.parametrize('kwargs', [dict(g=-.1), dict(g=1.), dict(g=float('nan')),
                                   dict(pattern_std=0.), dict(pattern_std=float('inf'))])
def test_invalid_stationary_parameters(kwargs, notebook):
    # Exceptions raised by the remote function are wrapped by testbook.
    with pytest.raises(TestbookRuntimeError) as error:
        notebook.ref('stationary')(**kwargs)
    assert error.value.eclass is ValueError


def test_notebook_structure():
    nbformat.validate(nbformat.read(NOTEBOOK, as_version=4))


def test_notebook_regression_matches_ols(notebook):
    means = np.asarray(notebook.ref('mean_states').tolist())
    beta = np.asarray(notebook.ref('beta').tolist())
    peak_indices = notebook.ref('peak_indices').tolist()
    # Independent one-hot OLS over replicated condition responses.
    responses = np.repeat(means, 3, axis=0)
    design = np.repeat(np.eye(2), 3, axis=0)
    fit = np.linalg.lstsq(design, responses.reshape(6, -1), rcond=None)[0].reshape(means.shape)
    for neuron in range(means.shape[2]):
        t = np.linalg.norm(fit[:, :, neuron], axis=0).argmax()
        assert peak_indices[neuron] == t
        np.testing.assert_allclose(beta[neuron], fit[:, t, neuron], atol=1e-12)


def test_preview_readout_and_inline_figures(notebook):
    readouts = np.asarray(notebook.ref('readouts').tolist())
    times = np.asarray(notebook.ref('times').tolist())
    assert readouts.shape == (TEST_TRIALS, 2, len(times))
    assert notebook.ref('mean_states').shape.resolve() == [2, len(times), TEST_SIZE]
    end = np.argmin(abs(times-15.))
    go, nogo = readouts.mean(axis=0)
    assert np.isfinite(readouts).all()
    assert go[end] > .5
    assert abs(nogo[end]) < .2
    assert go[end:].max() > go[end]  # Post-offset overshoot emerges naturally.
    assert abs(go[-1]) < .01
    images = [o for c in notebook.cells for o in c.get('outputs', [])
              if 'image/png' in o.get('data', {})]
    assert len(images) == 3


def test_exports(export_directory, notebook):
    with np.load(export_directory / 'simulation.npz', allow_pickle=False) as archive:
        parameters = json.loads(str(archive['parameters']))
        assert (parameters['size'], parameters['trials'], parameters['g']) == (TEST_SIZE, TEST_TRIALS, .1)
        np.testing.assert_array_equal(archive['readouts'], notebook.ref('readouts').tolist())
        np.testing.assert_array_equal(archive['beta'], notebook.ref('beta').tolist())
    for panel in 'CDE':
        for extension in ('png', 'svg'):
            assert (export_directory / f'figure3{panel}.{extension}').stat().st_size > 0
