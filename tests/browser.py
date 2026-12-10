"""Desktop layout and interaction tests with synthetic FastAPI fixtures.
The exact frontend is loaded inline; live HTTP transport is not tested.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from smoke import FakeEngine
import app as server
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright
server.engine=FakeEngine(); client=TestClient(server.app)
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='/usr/bin/chromium',args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1920,'height':960},device_scale_factor=1)
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    import json,base64
    root=Path(__file__).resolve().parents[1]
    data=client.get('/api/catalog').json()
    # Inline the exact frontend, bypassing this container's browser network restrictions.
    html=(root/'static/index.html').read_text().replace('<link rel="stylesheet" href="/static/style.css">','<style>'+(root/'static/style.css').read_text()+'</style>')
    run=client.post('/api/run/local',params={'name':'cat.jpg'}).json(); session=run['session']
    info=client.get('/api/info',params=dict(session=session,section=1,key='attention_weights')).json()
    plot=client.get('/api/plot',params=dict(session=session,section=1,key='attention_weights',view='query',head=8,token=1)).content
    keyplot=client.get('/api/plot',params=dict(session=session,section=1,key='k_linear',view='energy')).content
    png=base64.b64encode(plot).decode(); keypng=base64.b64encode(keyplot).decode(); image=base64.b64encode(client.get('/api/image',params={'session':session}).content).decode()
    fixture=json.dumps(dict(catalog=data,run=run,info=info,png=png,keypng=keypng,image=image),ensure_ascii=False)
    mock="""<script>const fixture="""+fixture+""";window.fetch=async(path)=>{if(path.startsWith('/api/catalog'))return new Response(JSON.stringify(fixture.catalog));if(path.startsWith('/api/run/'))return new Response(JSON.stringify(fixture.run));if(path.startsWith('/api/info'))return new Response(JSON.stringify(fixture.info));if(path.startsWith('/api/plot'))return new Response(Uint8Array.from(atob(path.includes('key=k_linear')?fixture.keypng:fixture.png),c=>c.charCodeAt(0)));throw Error(path)};const old=Object.getOwnPropertyDescriptor(HTMLImageElement.prototype,'src');Object.defineProperty(HTMLImageElement.prototype,'src',{get:old.get,set:function(v){old.set.call(this,v.startsWith('/api/image')?'data:image/png;base64,'+fixture.image:v)}});</script>"""
    html=html.replace('<script src="/static/app.js"></script>',mock+'<script>'+(root/'static/app.js').read_text()+'</script>')
    page.set_content(html)
    page.wait_for_selector('.stage');assert page.locator('.stage').count()==14
    data=client.get('/api/catalog').json()
    for sec in (0,1,13):
        page.locator(f'.stage[data-section="{sec}"]').click()
        for g in data['sections'][sec]['groups']:
            for o in g['ops']:
                n=page.locator(f'#miniDiagram .node[data-key="{o["key"]}"]:not(.headnode)').first
                assert n.count()==1, (sec,o['key']);n.click()
                assert page.locator('#shape').inner_text()==o['shape'];assert page.locator('#inputShape').inner_text()==o['input_shape']
                page.locator('#explain').click();assert page.locator('#lesson').is_visible();assert o['example'] in page.locator('#lessonContent').inner_text();page.locator('#lessonView').click(); assert 'How this visualization is calculated' in page.locator('#lessonContent').inner_text(); page.locator('#lessonOp').click(); page.locator('#closeLesson').click()
        assert page.evaluate('document.documentElement.scrollHeight <= innerHeight && document.documentElement.scrollWidth <= innerWidth')
    page.locator('.stage[data-section="1"]').click();page.locator('.headnode[data-head="8"]').click();assert page.locator('#head').input_value()=='8'
    assert page.locator('#tokenWrap').is_visible();page.locator('#view').select_option('matrix');assert not page.locator('#tokenWrap').is_visible()
    page.locator('#localImage').select_option('cat.jpg');page.locator('#runLocal').click();page.wait_for_selector('#plot:not(.hidden)',timeout=30000)
    page.locator('#view').select_option('query');page.wait_for_selector('#plot:not(.hidden)',timeout=30000)
    geo=page.evaluate('''() => { const r=s=>document.querySelector(s).getBoundingClientRect();return {left:r('.structure').toJSON(),top:r('.architecture').toJSON(),right:r('.inspector').toJSON(),status:r('#status').toJSON(),header:r('header').toJSON()}}''')
    assert geo['left']['right'] < geo['top']['left'] and geo['left']['right'] < geo['right']['left']
    assert abs(geo['left']['top']-geo['top']['top'])<2 and geo['top']['bottom']<geo['right']['top']
    assert geo['status']['bottom']<=geo['header']['bottom']
    page.screenshot(path='/mnt/data/vit_v3_preview.png')
    page.locator('#miniDiagram .node[data-key="k_linear"]').click();page.wait_for_selector('#plot:not(.hidden)',timeout=30000);page.screenshot(path='/mnt/data/vit_v3_key_magnitude.png');page.locator('#explain').click();assert '768 × 768' in page.locator('#lessonContent').inner_text();page.screenshot(path='/mnt/data/vit_v3_explanation.png')
    page.locator('#lessonView').click();assert 'L2 magnitude' in page.locator('#lessonContent').inner_text();page.screenshot(path='/mnt/data/vit_v3_visualization.png')
    page.locator('#view').select_option('matrix');assert '197 token/patch rows' in page.locator('#lessonContent').inner_text();assert page.locator('#lesson').is_visible()
    assert not errors,errors
    print('PASS: all 39 distinct step nodes, shapes, explanations, 14 stages, head selection, contextual token control, desktop viewport, fixture-backed UI image workflow')
    browser.close()
