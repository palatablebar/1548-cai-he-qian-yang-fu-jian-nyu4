import pytest
from proofswatch.entry import app
from proofswatch.pipeline import execute, open_fixture, preview

ROUTE = '/api/proofswatch'


def test_preset_workbench_has_real_business_rows():
    output = app.test_client().get(ROUTE+'/overview').get_json()
    assert len(output['metrics']) == 6 and len(output['sections']) == 9
    assert len(output['rows']) >= 10
    assert output['model'] == '高斯朴素贝叶斯签样'


def test_blind_trial_stage_reconciles_predictions_and_outcomes():
    from proofswatch.press_shifts.service import build_windows
    from proofswatch.print_tickets.service import load_samples
    output = app.test_client().get(ROUTE+'/overview').get_json()
    blind = output['blind_trial']
    stage = next(section for section in output['sections'] if section['key'] == 'blind_trial')
    assert blind['status'] == 'READY' and blind['held_orders'] > 0
    assert 0 < blind['held_positives'] < blind['held_count']
    assert len(blind['tickets']) == blind['held_count']
    # 盲测订单与印版均不得出现在任何分窗的保留样本中。
    dataset = open_fixture()
    intake = load_samples(dataset['records'], dataset['as_of'])
    windows = build_windows(intake.entries)
    held_orders, held_plates = set(blind['held_order_ids']), set(blind['held_plate_ids'])
    held_keys = set(blind['held_keys'])
    for _, items in windows.partitions():
        for row in items:
            if row.key in held_keys:
                continue
            assert row.order_id not in held_orders
            assert row.plate_id not in held_plates
    assert stage['summary'].startswith('盲测')
    assert any('盲测订单核对' in row for row in stage['records'])


def test_blind_trial_is_stable_under_reorder_and_capacity():
    dataset = open_fixture()
    forward = execute(dataset['records'])
    backward = execute(list(reversed(dataset['records'])), capacity=7, mode='focus')
    assert forward['blind_trial'] == backward['blind_trial']
    assert forward['blind_trial']['held_keys'] == backward['blind_trial']['held_keys']


def test_scenario_reallocates_business_capacity():
    test_client = app.test_client()
    tight = test_client.post(ROUTE+'/run',json={'capacity':1}).get_json()
    wide = test_client.post(ROUTE+'/run',json={'capacity':60,'strategy':'focus'}).get_json()
    assert tight['feature_stamp'] == wide['feature_stamp']
    assert tight['rows'] != wide['rows']
    assert tight['run_id'] != wide['run_id']


def test_windows_refuse_bad_document():
    response = app.test_client().post(ROUTE+'/run',json={'records':[{}]})
    assert response.status_code == 422 and response.get_json()['code'] == 'INVALID_BATCH'


def test_exact_health_and_template_match():
    test_client = app.test_client()
    assert test_client.get('/health').get_json() == {'status':'ok','service':'proofswatch'}
    assert '彩盒签样复检' in test_client.get('/').get_data(as_text=True)
    assert test_client.get('/static/desk.js').status_code == 200


def test_entered_data_matches_preset_when_identical():
    result = app.test_client().post(ROUTE+'/run',json=open_fixture())
    assert result.status_code == 200
    assert result.get_json()['run_id'] == preview()['run_id']


def test_input_order_cannot_change_disposition():
    dataset = open_fixture()
    forward = execute(dataset['records'])
    backward = execute(list(reversed(dataset['records'])))
    assert forward['run_id'] == backward['run_id']
    assert forward['rows'] == backward['rows']


def test_changed_profile_fetches_matching_stage():
    web = app.test_client()
    run = web.post(ROUTE+'/run',json={'capacity':6, 'strategy':'focus'}).get_json()
    dispatch = next(section for section in run['sections'] if section['key'] == 'swatch_rescan')
    found = web.get(ROUTE+'/stages/'+dispatch['key']+'?capacity=6&strategy=focus')
    assert found.status_code == 200
    assert found.get_json() == {**dispatch,'run_id':run['run_id']}


@pytest.mark.parametrize('capacity',[0,True,61,None,'8',3.5])
def test_capacity_type_check(capacity):
    response = app.test_client().post(ROUTE+'/run',json={'capacity':capacity})
    assert response.status_code == 422
