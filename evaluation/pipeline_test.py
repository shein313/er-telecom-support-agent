"""Оффлайн-тесты pipeline: Router + Filtered RAG + fallback.

Реальные запросы к OpenRouter не выполняются: клиент всегда подменяется
фейковым объектом, который либо отдает подготовленный ответ, либо падает.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from src import config, db, escalation, store
from src import telecom_pipeline as p
from src.context_dialogue import contextual_turn


# --------------------------------------------------------------------------- #
# Фейковый OpenRouter-клиент
# --------------------------------------------------------------------------- #

class _FakeCompletions:
    def __init__(self, behaviour):
        self._behaviour = behaviour
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._behaviour(kwargs)


class _FakeClient:
    def __init__(self, behaviour):
        self.completions = _FakeCompletions(behaviour)
        self.chat = SimpleNamespace(completions=self.completions)


# Вопросы, которые локальный регламент не покрывает: их должна обработать LLM.
# Признак нестандартности — просьба «объясни/сравни», которую не решить одним
# шагом регламента.
ROUTER_LLM_Q = ('Объясни, пожалуйста, как сравнить пароль от Wi-Fi с паролем от панели '
                'управления роутером и что лучше сделать в моём случае?')
LOS_LLM_Q = ('На роутере горит красный LOS, объясни подробно, почему так произошло и '
             'что лучше сделать в первую очередь?')
TV_LLM_Q = ('Проблемы с ТВ-приставкой: пишет нет сигнала, объясни подробно, почему так '
            'происходит и что лучше проверить первым?')
FACTS_LLM_Q = ('Объясни, пожалуйста: скорость 93 мбит, по кабелю ниже чем по 5 ггц — '
               'что лучше проверить и почему?')


def _completion(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _answer_json(reply='Проверьте наклейку на роутере со стандартным паролем.',
                 action='answer', category='router_setup', sources=('KB-006',)):
    return json.dumps({'reply': reply, 'action': action, 'category': category,
                       'sources': list(sources)}, ensure_ascii=False)


def _boom(_kwargs):
    raise RuntimeError('connection refused')


def _doc_payloads(client):
    """Запросы, содержащие отфильтрованный контекст (поле documents)."""
    payloads = []
    for call in client.completions.calls:
        try:
            payload = json.loads(call['messages'][1]['content'])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and 'documents' in payload:
            payloads.append(payload)
    return payloads


def _with_client(agent, behaviour):
    """Контекстный менеджер без зависимостей: подменить и вернуть клиента."""
    class _Ctx:
        def __enter__(self):
            self.client = _FakeClient(behaviour)
            self._json_mode = getattr(agent, '_json_mode_supported', None)
            agent._json_mode_supported = None
            agent.client = self.client
            return self.client

        def __exit__(self, *exc):
            agent.client = None
            agent._json_mode_supported = self._json_mode
            return False

    return _Ctx()


# --------------------------------------------------------------------------- #
# Проверки Router и Filtered RAG
# --------------------------------------------------------------------------- #

def check_categories(agent):
    cases = [
        ('На роутере горит красный LOS', 'tech_issue'),
        ('Как поменять пароль Wi-Fi?', 'router_setup'),
        ('Не работает телевизор', 'tv_issue'),
        ('Мне дважды списали деньги за интернет', 'billing'),
        ('Хочу поговорить с оператором', 'escalation'),
        ('Самый дешёвый тариф без телевидения', 'billing'),
        ('Посоветуйте тариф без ТВ', 'billing'),
    ]
    for text, expected in cases:
        actual = agent._heuristic(text)['category']
        assert actual == expected, f'{text!r}: ожидалось {expected}, получено {actual}'


def check_filtered_retrieval(agent):
    samples = {
        'tech_issue': ('горит красный LOS на терминале', 'KB-001'),
        'router_setup': ('как поменять пароль от Wi-Fi', 'KB-006'),
        'tv_issue': ('приставка пишет нет сигнала', 'KB-005'),
        'billing': ('сколько стоит самый дешёвый тариф', 'KB-008'),
        'escalation': ('хочу расторгнуть договор', 'KB-007'),
    }
    for category, (query, expected_doc) in samples.items():
        results = agent.retrieve(query, category)
        assert results, f'пустой поиск для категории {category}'
        found_ids = {item['doc']['doc_id'] for item in results}
        assert found_ids <= set(p.CATEGORY_DOC_MAP[category]), (category, found_ids)
        top = results[0]['doc']['doc_id']
        assert top == expected_doc, f'{category}: ожидался {expected_doc}, найден {top}'
    # billing различает тарифы, списания и зачисления
    assert agent.retrieve('почему списалось больше обычного', 'billing')[0]['doc']['doc_id'] == 'KB-004'
    assert agent.retrieve('оплатил через СБП, деньги не пришли', 'billing')[0]['doc']['doc_id'] == 'KB-003'


# --------------------------------------------------------------------------- #
# Тесты contextual_turn
# --------------------------------------------------------------------------- #

def test_only_retrieved_documents_sent(agent):
    with _with_client(agent, lambda kw: _completion(_answer_json())) as client:
        turn = contextual_turn(agent, 'filtered-rag', ROUTER_LLM_Q)
    payloads = _doc_payloads(client)
    assert payloads, 'LLM не получил отфильтрованный контекст'
    documents = payloads[-1]['documents']
    assert [d['doc_id'] for d in documents] == ['KB-006'], documents
    assert 'KB-003' not in json.dumps(payloads[-1], ensure_ascii=False)
    assert 'KB-005' not in json.dumps(payloads[-1], ensure_ascii=False)
    assert turn.route == 'llm_answer' and turn.reply
    assert turn.citations and turn.citations[0]['doc_id'] == 'KB-006'


def test_fallback_when_openrouter_unavailable(agent):
    with _with_client(agent, _boom):
        turn = contextual_turn(agent, 'fallback-net', ROUTER_LLM_Q)
    assert turn.route.startswith('fallback'), turn.route
    assert 'парол' in turn.reply.lower()
    assert 'openrouter' not in turn.reply.lower()
    assert 'traceback' not in turn.reply.lower()
    assert 'ошибк' not in turn.reply.lower()
    messages = store.get_messages('fallback-net')
    assert sum(1 for m in messages if m['role'] == 'user') == 1
    assert sum(1 for m in messages if m['role'] == 'assistant') == 1
    assert escalation.session_ticket('fallback-net') is None
    assert turn.citations and turn.citations[0]['doc_id'] == 'KB-006'


def test_fallback_on_invalid_json(agent):
    with _with_client(agent, lambda kw: _completion('это не JSON, а обычный текст')):
        turn = contextual_turn(agent, 'fallback-json', LOS_LLM_Q)
    assert turn.route.startswith('fallback'), turn.route
    assert 'los' in turn.reply.lower()
    assert sum(1 for m in store.get_messages('fallback-json') if m['role'] == 'assistant') == 1


def test_fallback_on_empty_answer(agent):
    with _with_client(agent, lambda kw: _completion(None)):
        turn = contextual_turn(agent, 'fallback-empty', TV_LLM_Q)
    assert turn.route.startswith('fallback'), turn.route
    assert 'hdmi' in turn.reply.lower()
    assert sum(1 for m in store.get_messages('fallback-empty') if m['role'] == 'assistant') == 1


def test_retry_without_response_format(agent):
    def behaviour(kw):
        if 'response_format' in kw:
            error = RuntimeError('response_format is not supported by this model')
            error.status_code = 400
            raise error
        return _completion(_answer_json())

    with _with_client(agent, behaviour) as client:
        turn = contextual_turn(agent, 'json-mode', ROUTER_LLM_Q)
    assert turn.route == 'llm_answer', turn.route
    assert any('response_format' not in call for call in client.completions.calls)


def test_generic_400_retries_without_json_mode(agent):
    """400 без явной причины считается проблемой JSON-режима и повторяется без него."""
    def behaviour(kw):
        if 'response_format' in kw:
            error = RuntimeError('Bad Request')
            error.status_code = 400
            raise error
        return _completion(_answer_json())

    with _with_client(agent, behaviour) as client:
        data = agent.chat_json([{'role': 'user', 'content': 'x'}])
    assert data['reply']
    assert len(client.completions.calls) == 2
    assert 'response_format' not in client.completions.calls[1]


def test_400_model_not_found_is_not_json_mode(agent):
    """400 «model not found» не должен приводить к повтору без response_format."""
    class BadRequest(RuntimeError):
        status_code = 400

    def fail(kw):
        raise BadRequest('model not found: openrouter/free')

    with _with_client(agent, fail) as client:
        try:
            agent.chat_json([{'role': 'user', 'content': 'x'}])
        except BadRequest:
            pass
        else:
            raise AssertionError('ожидалось исключение')
    assert len(client.completions.calls) == 1


def test_consent_after_offer_creates_ticket(agent):
    """Короткая реплика «Да, оформите» находит регламент и создаёт заявку без LLM."""
    def behaviour(kw):
        payload = json.loads(kw['messages'][1]['content'])
        assert {d['doc_id'] for d in payload['documents']} <= {'KB-006'}, payload['documents']
        return _completion(_answer_json(reply='Оформить заявку на сброс пароля?', action='offer'))

    baseline = len(escalation.list_tickets())
    with _with_client(agent, behaviour) as client:
        first = contextual_turn(agent, 'consent', ROUTER_LLM_Q)
        calls_before = len(client.completions.calls)
        second = contextual_turn(agent, 'consent', 'Да, оформите.')
    assert first.route == 'llm_offer' and not first.escalated
    assert second.escalated and second.ticket
    assert len(client.completions.calls) == calls_before, \
        'согласие после предложения не должно вызывать LLM'
    assert len(escalation.list_tickets()) == baseline + 1
    assert second.citations and second.citations[0]['doc_id'] == 'KB-006'


def test_http_error_and_json_parsing(agent):
    """HTTP 5xx уводит чат в локальный RAG; JSON разбирается терпимо."""
    class HttpError(RuntimeError):
        status_code = 500

    def http_fail(kw):
        raise HttpError('Internal Server Error')

    with _with_client(agent, http_fail) as client:
        turn = contextual_turn(agent, 'http-500', LOS_LLM_Q)
    assert turn.route.startswith('fallback'), turn.route
    assert all('response_format' in call for call in client.completions.calls), \
        'повтор 5xx не должен менять параметры запроса'

    fenced = '```json\n{"reply": "ok", "action": "answer", "category": "tech_issue", "sources": ["KB-001"]}\n```'
    assert p.parse_json_object(fenced)['reply'] == 'ok'
    for broken in ('', 'это не json', '[1, 2, 3]'):
        try:
            p.parse_json_object(broken)
        except ValueError:
            continue
        raise AssertionError(f'для {broken!r} ожидалось ValueError')


def test_retry_policy(agent):
    """Повторяются только временные ошибки; 401/402/404 — сразу наверх."""
    class HttpError(RuntimeError):
        def __init__(self, status):
            super().__init__(f'HTTP {status}')
            self.status_code = status

    def attempts_for(status):
        calls = {'n': 0}

        def behaviour(kw):
            calls['n'] += 1
            raise HttpError(status)

        with _with_client(agent, behaviour):
            try:
                agent._create_completion(model='openrouter/free',
                                         messages=[{'role': 'user', 'content': 'x'}])
            except HttpError:
                pass
            else:
                raise AssertionError(f'для HTTP {status} ожидалось исключение')
        return calls['n']

    assert attempts_for(500) == 2, '500 должен повторяться один раз'
    assert attempts_for(429) == 2, '429 должен повторяться один раз'
    assert attempts_for(401) == 1, '401 не повторяется'
    assert attempts_for(402) == 1, '402 не повторяется'
    assert attempts_for(404) == 1, '404 не повторяется'


def test_retry_on_rate_limit(agent):
    """429 повторяется, и успешный повтор возвращает результат."""
    state = {'calls': 0}

    def behaviour(kw):
        state['calls'] += 1
        if state['calls'] == 1:
            error = RuntimeError('rate limited')
            error.status_code = 429
            raise error
        return _completion(_answer_json())

    with _with_client(agent, behaviour):
        response = agent._create_completion(model='openrouter/free',
                                            messages=[{'role': 'user', 'content': 'x'}])
    assert state['calls'] == 2
    assert response.choices[0].message.content


def test_no_retry_when_free_models_unavailable(agent):
    """404 «No endpoints found» — не ошибка response_format: второго запроса нет."""
    class NotFound(RuntimeError):
        status_code = 404

    def fail(kw):
        raise NotFound('No endpoints found for openrouter/free')

    with _with_client(agent, fail) as client:
        try:
            agent.chat_json([{'role': 'user', 'content': 'x'}])
        except NotFound:
            pass
        else:
            raise AssertionError('ожидалось исключение')
    assert len(client.completions.calls) == 1, '404 не должен повторяться без response_format'
    assert 'response_format' in client.completions.calls[0]


def test_list_content_parts_are_parsed(agent):
    """content как список частей приводится к строке, а не к Python-repr."""
    def behaviour(kw):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=[{'type': 'text', 'text': _answer_json()}]))])

    with _with_client(agent, behaviour):
        data = agent.chat_json([{'role': 'user', 'content': 'x'}])
    assert data['reply']


def test_content_parts_as_plain_strings(agent):
    """content как список строк тоже должен склеиваться в JSON."""
    def behaviour(kw):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=['{"reply": "ok", ', '"action": "answer", ',
                     '"category": "tech_issue", ', '"sources": ["KB-001"]}']))])

    with _with_client(agent, behaviour):
        data = agent.chat_json([{'role': 'user', 'content': 'x'}])
    assert data['reply'] == 'ok'


def test_reasoning_parts_are_ignored(agent):
    """Части reasoning не должны попадать в JSON-ответ."""
    def behaviour(kw):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=[{'type': 'reasoning', 'text': 'долго думаю...'},
                     {'type': 'text', 'text': _answer_json()}]))])

    with _with_client(agent, behaviour):
        data = agent.chat_json([{'role': 'user', 'content': 'x'}])
    assert data['reply']


def test_reasoning_only_content_raises_descriptive_error(agent):
    """Пустой content с reasoning даёт EmptyCompletionError с причиной."""
    def behaviour(kw):
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=None, reasoning='думаю...'),
            finish_reason='length')])

    with _with_client(agent, behaviour):
        try:
            agent.chat_json([{'role': 'user', 'content': 'x'}], max_tokens=100)
        except p.EmptyCompletionError as exc:
            assert exc.finish_reason == 'length'
            assert exc.has_reasoning
            assert 'finish_reason=length' in str(exc)
        else:
            raise AssertionError('ожидалось EmptyCompletionError')


def test_refusal_content_raises_descriptive_error(agent):
    """Отказ модели (refusal) не маскируется под обычный ответ."""
    def behaviour(kw):
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=None, refusal='I cannot help'),
            finish_reason='stop')])

    with _with_client(agent, behaviour):
        try:
            agent.chat_json([{'role': 'user', 'content': 'x'}])
        except p.EmptyCompletionError as exc:
            assert exc.refusal == 'I cannot help'
        else:
            raise AssertionError('ожидалось EmptyCompletionError')


def test_empty_completion_retries_with_more_tokens(agent):
    """finish_reason=length повторяется с увеличенным max_tokens."""
    state = {'calls': 0}

    def behaviour(kw):
        state['calls'] += 1
        if state['calls'] == 1:
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=None, reasoning='думаю...'),
                finish_reason='length')])
        return _completion(_answer_json())

    with _with_client(agent, behaviour) as client:
        data = agent.chat_json([{'role': 'user', 'content': 'x'}], max_tokens=100)
    assert data['reply']
    assert state['calls'] == 2
    assert client.completions.calls[1]['max_tokens'] > client.completions.calls[0]['max_tokens']


def test_parse_json_with_trailing_text(agent):
    """JSON с пояснением после объекта разбирается по первому объекту."""
    raw = ('{"reply": "ok", "action": "answer", "category": "tech_issue", '
           '"sources": ["KB-001"]} дополнительный текст')
    assert p.parse_json_object(raw)['reply'] == 'ok'


def test_describe_error_includes_message(agent):
    """В логах должна быть видна причина ValueError, а не только имя класса."""
    described = p._describe_error(ValueError('empty completion (finish_reason=length)'))
    assert 'empty completion' in described
    assert 'finish_reason=length' in described


def test_dialogue_remembers_speed(agent):
    """Бот не спрашивает скорость повторно и не повторяет совет про 5 ГГц."""
    with _with_client(agent, _boom):
        first = contextual_turn(agent, 'speed-ctx', 'Низкая скорость Wi-Fi')
        second = contextual_turn(agent, 'speed-ctx',
                                 'почему то по кабелю ниже чем по 5 ггц')
        third = contextual_turn(
            agent, 'speed-ctx',
            'тариф самый нищий, не помню какой именно, а скорость - загрузка и отдача 93 мбит')
    assert 'скорост' in first.reply.lower()
    assert '5 ггц' not in second.reply.lower()
    assert 'какая скорость' not in third.reply.lower()
    assert '93' in third.reply
    assert third.route.endswith('offer'), third.route


def test_local_dialogue_never_repeats_question(agent):
    """Локальный сценарий не повторяет вопрос о скорости и не зовёт LLM."""
    with _with_client(agent, _boom) as client:
        contextual_turn(agent, 'llm-speed', 'Низкая скорость Wi-Fi')
        second = contextual_turn(agent, 'llm-speed', 'по кабелю ниже чем по 5 ггц')
        turn = contextual_turn(agent, 'llm-speed', 'тариф не помню, скорость 93 мбит')
    assert '5 ггц' not in second.reply.lower()
    assert 'какая скорость' not in turn.reply.lower()
    assert '93' in turn.reply
    assert turn.route.endswith('offer'), turn.route
    assert len(client.completions.calls) == 0, 'типовой сценарий не должен звать LLM'


def test_llm_repeated_question_is_guarded(agent):
    """Даже если LLM снова спрашивает скорость, guard заменяет ответ."""
    def behaviour(kw):
        return _completion(_answer_json(reply='Какая скорость по кабелю и какой у вас тариф?',
                                        action='answer', category='tech_issue',
                                        sources=('KB-002',)))

    with _with_client(agent, behaviour):
        contextual_turn(agent, 'llm-guard', FACTS_LLM_Q)
        turn = contextual_turn(agent, 'llm-guard', 'тариф не помню, скорость 93 мбит')
    assert 'какая скорость' not in turn.reply.lower()
    assert '93' in turn.reply
    assert turn.route.endswith('offer'), turn.route


def test_known_facts_sent_to_llm(agent):
    """LLM получает уже сообщённые факты, чтобы не спрашивать их снова."""
    def behaviour(kw):
        return _completion(_answer_json(reply='Проверьте кабель.', action='answer',
                                        category='tech_issue', sources=('KB-002',)))

    with _with_client(agent, behaviour) as client:
        contextual_turn(agent, 'facts-payload', FACTS_LLM_Q)
    payloads = _doc_payloads(client)
    assert payloads
    assert payloads[-1]['known_facts']['speeds'] == ['93']
    assert payloads[-1]['known_facts']['on_5ghz'] is True


def test_dialogue_offers_ticket_and_creates(agent):
    """После сообщённой скорости бот предлагает заявку, а «да» её создаёт."""
    baseline = len(escalation.list_tickets())
    with _with_client(agent, _boom):
        contextual_turn(agent, 'speed-ticket', 'Низкая скорость Wi-Fi')
        contextual_turn(agent, 'speed-ticket', 'почему то по кабелю ниже чем по 5 ггц')
        offer = contextual_turn(
            agent, 'speed-ticket',
            'тариф самый нищий, не помню какой именно, а скорость - загрузка и отдача 93 мбит')
        assert offer.route.endswith('offer'), offer.route
        assert not offer.escalated
        created = contextual_turn(agent, 'speed-ticket', 'да')
    assert created.escalated and created.ticket
    assert len(escalation.list_tickets()) == baseline + 1
    assert any(t['id'] == created.ticket['id'] for t in escalation.list_tickets())


def test_ticket_appears_in_admin_list(agent):
    """Созданная заявка видна в том же списке, что отдаёт /admin/tickets."""
    baseline = len(escalation.list_tickets())
    with _with_client(agent, _boom):
        turn = contextual_turn(agent, 'admin-list', 'Оформите заявку на выезд инженера.')
    assert turn.escalated and turn.ticket
    tickets = escalation.list_tickets()
    assert len(tickets) == baseline + 1
    assert any(t['id'] == turn.ticket['id'] for t in tickets)
    from src import api
    assert any(t['id'] == turn.ticket['id'] for t in api.admin_tickets()['tickets'])


def test_no_duplicate_ticket_and_status_offline(agent):
    baseline = len(escalation.list_tickets())
    store.ensure_session('dup-session')
    created = escalation.escalate('dup-session', intent='billing', sentiment=0.0,
                                  reason='тест', latest_message='тест')
    with _with_client(agent, _boom):
        contextual_turn(agent, 'dup-session', 'Да, оформите.')
        status_turn = contextual_turn(agent, 'dup-session', 'Какой статус моей заявки?')
    assert len(escalation.list_tickets()) == baseline + 1
    assert status_turn.route == 'local_status'
    assert 'открыта' in status_turn.reply
    assert status_turn.ticket['id'] == created['id']


def test_explicit_request_creates_single_ticket_offline(agent):
    baseline = len(escalation.list_tickets())
    with _with_client(agent, _boom):
        first = contextual_turn(agent, 'explicit-ticket', 'Оформите заявку на выезд инженера.')
        second = contextual_turn(agent, 'explicit-ticket', 'Оформите заявку на выезд инженера.')
    assert first.escalated and first.ticket
    assert second.ticket['id'] == first.ticket['id']
    assert len(escalation.list_tickets()) == baseline + 1
    assert 'уже создана' in second.reply


def test_out_of_scope_without_model(agent):
    with _with_client(agent, _boom):
        turn = contextual_turn(agent, 'scope', 'Расскажи рецепт борща')
    assert turn.route == 'blocked'
    assert 'ЭР-Телеком' in turn.reply


# --------------------------------------------------------------------------- #
# Согласие на заявку: явное состояние pending_offer
# --------------------------------------------------------------------------- #

def _tv_dialogue_to_offer(agent, session_id):
    """Довести ТВ-диалог до предложения заявки (LLM недоступен)."""
    with _with_client(agent, _boom):
        contextual_turn(agent, session_id, 'Проблемы с ТВ-приставкой')
        contextual_turn(agent, session_id, 'не горит')
        contextual_turn(agent, session_id, 'попробовал все, не работает')
        offer = contextual_turn(agent, session_id,
                                'не сработало, ничего не появилось и не загорелось')
    return offer


def test_tv_consent_creates_ticket_with_context(agent):
    """«Да» после предложения создаёт одну заявку с категорией tv_issue."""
    baseline = len(escalation.list_tickets())
    offer = _tv_dialogue_to_offer(agent, 'tv-consent')
    assert offer.route == 'local_offer', offer.route
    assert not offer.escalated
    with _with_client(agent, _boom):
        created = contextual_turn(agent, 'tv-consent', 'да')
    assert created.escalated and created.ticket
    assert created.ticket['intent'] == 'tv_issue', created.ticket
    assert 'телевид' in created.ticket['subject'].lower(), created.ticket['subject']
    assert len(escalation.list_tickets()) == baseline + 1
    # Заявка видна в том же списке, что отдаёт /admin/tickets.
    from src import api
    assert any(t['id'] == created.ticket['id'] for t in api.admin_tickets()['tickets'])


def test_negative_consent_cancels_offer(agent):
    """«Нет» отменяет оформление и не создаёт заявку."""
    baseline = len(escalation.list_tickets())
    offer = _tv_dialogue_to_offer(agent, 'tv-decline')
    assert offer.route == 'local_offer'
    with _with_client(agent, _boom):
        declined = contextual_turn(agent, 'tv-decline', 'нет, не надо')
        after = contextual_turn(agent, 'tv-decline', 'да')
    assert not declined.escalated
    assert 'не создаю' in declined.reply.lower()
    assert not after.escalated
    assert len(escalation.list_tickets()) == baseline


def test_consent_without_category_asks_only_missing_field(agent):
    """Если не хватает категории, бот спрашивает только её и не начинает диагностику."""
    baseline = len(escalation.list_tickets())
    sid = 'missing-cat'
    store.ensure_session(sid)
    store.add_message(sid, 'user', 'Помогите')
    store.add_message(sid, 'assistant', 'Оформить заявку?', intent='incomplete_query',
                      route='fallback_offer')
    with _with_client(agent, _boom):
        asked = contextual_turn(agent, sid, 'да')
        assert not asked.escalated
        assert 'к какой услуге' in asked.reply.lower()
        assert len(escalation.list_tickets()) == baseline
        created = contextual_turn(agent, sid, 'телевидение')
    assert created.escalated and created.ticket
    assert created.ticket['intent'] == 'tv_issue'
    assert len(escalation.list_tickets()) == baseline + 1


def test_repeated_consent_does_not_duplicate(agent):
    """Повторное «да» после создания заявки не создаёт дубликат."""
    baseline = len(escalation.list_tickets())
    _tv_dialogue_to_offer(agent, 'dup-consent')
    with _with_client(agent, _boom):
        first = contextual_turn(agent, 'dup-consent', 'да')
        second = contextual_turn(agent, 'dup-consent', 'да')
    assert first.escalated and first.ticket
    assert second.ticket['id'] == first.ticket['id']
    assert 'уже создана' in second.reply.lower()
    assert len(escalation.list_tickets()) == baseline + 1


def test_consent_uses_no_llm(agent):
    """Согласие на заявку не должно обращаться к OpenRouter."""
    _tv_dialogue_to_offer(agent, 'no-llm-consent')
    with _with_client(agent, _boom) as client:
        calls_before = len(client.completions.calls)
        created = contextual_turn(agent, 'no-llm-consent', 'да')
    assert created.escalated
    assert len(client.completions.calls) == calls_before, \
        'согласие не должно вызывать LLM'


def test_tv_offer_from_llm_then_consent(agent):
    """Предложение от LLM тоже включает pending_offer, и «да» создаёт заявку."""
    baseline = len(escalation.list_tickets())

    def behaviour(kw):
        return _completion(_answer_json(
            reply='Проверьте HDMI. Оформить заявку специалисту?',
            action='offer', category='tv_issue', sources=('KB-005',)))

    with _with_client(agent, behaviour) as client:
        first = contextual_turn(agent, 'tv-llm-offer', TV_LLM_Q)
        assert first.route == 'llm_offer', first.route
        calls_before = len(client.completions.calls)
        created = contextual_turn(agent, 'tv-llm-offer', 'да')
    assert created.escalated and created.ticket
    assert created.ticket['intent'] == 'tv_issue'
    assert len(client.completions.calls) == calls_before, \
        'согласие после LLM-предложения не должно вызывать LLM'
    assert len(escalation.list_tickets()) == baseline + 1


def test_clear_message_uses_no_llm(agent):
    """Однозначный вопрос с готовым регламентом обслуживается без LLM."""
    with _with_client(agent, _boom) as client:
        turn = contextual_turn(agent, 'one-call', 'Как поменять пароль от Wi-Fi?')
    assert len(client.completions.calls) == 0, client.completions.calls
    assert turn.route == 'local_rag', turn.route
    assert 'парол' in turn.reply.lower()


def test_classification_does_not_retry_on_length(agent):
    """Router не повторяет запрос при finish_reason=length, а берёт эвристику."""
    state = {'calls': 0}

    def behaviour(kw):
        state['calls'] += 1
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=None, reasoning='думаю...'),
            finish_reason='length')])

    with _with_client(agent, behaviour):
        result = agent.classify('непонятный запрос', [])
    assert result['category'] == 'incomplete_query'
    assert state['calls'] == 1, 'классификатор не должен повторяться с большим max_tokens'


def test_llm_metrics_recorded(agent):
    """После хода сохраняются метрики времени и числа попыток LLM."""
    with _with_client(agent, _boom):
        contextual_turn(agent, 'metrics', ROUTER_LLM_Q)
    metrics = p.get_last_llm_metrics()
    assert metrics is not None
    assert metrics['calls'] >= 1
    assert metrics['attempts'] >= 1
    assert 'answer' in metrics['by_stage']


def test_tv_context_is_preserved(agent):
    """Короткое «не работает» не переключает ТВ-диалог на tech_issue."""
    with _with_client(agent, _boom):
        contextual_turn(agent, 'tv-context', 'Проблемы с ТВ-приставкой')
        turn = contextual_turn(agent, 'tv-context', 'попробовал все, не работает')
    text = turn.reply.lower()
    assert 'приставк' in text or 'hdmi' in text or 'телевид' in text, turn.reply


# --------------------------------------------------------------------------- #
# Гибридная схема: локальные типовые сценарии и резервная роль LLM
# --------------------------------------------------------------------------- #

def test_tv_typical_dialogue_uses_no_llm(agent):
    """Типовой ТВ-сценарий с готовым регламентом обслуживается без OpenRouter."""
    with _with_client(agent, _boom) as client:
        first = contextual_turn(agent, 'tv-local', 'Проблемы с ТВ-приставкой')
        second = contextual_turn(agent, 'tv-local', 'не горит')
        third = contextual_turn(agent, 'tv-local', 'попробовал все, не работает')
    assert len(client.completions.calls) == 0, client.completions.calls
    assert first.route == 'local_rag' and 'hdmi' in first.reply.lower()
    assert second.route == 'local_rag' and 'hdmi' in second.reply.lower()
    assert third.route == 'local_rag'
    # Диагностика идёт по шагам регламента, а не повторяет один и тот же вопрос.
    assert len({first.reply, second.reply, third.reply}) == 3


def test_offer_after_failures_is_local(agent):
    """Стандартное предложение заявки после неудач формируется без LLM."""
    with _with_client(agent, _boom) as client:
        for text in ('Проблемы с ТВ-приставкой', 'не горит',
                     'попробовал все, не работает'):
            contextual_turn(agent, 'tv-offer-local', text)
        calls_before = len(client.completions.calls)
        offer = contextual_turn(agent, 'tv-offer-local',
                                'не сработало, ничего не появилось и не загорелось')
    assert offer.route == 'local_offer', offer.route
    assert not offer.escalated
    assert len(client.completions.calls) == calls_before == 0


def test_nonstandard_question_reaches_llm(agent):
    """Нестандартный вопрос по-прежнему обрабатывает модель."""
    with _with_client(agent, lambda kw: _completion(_answer_json())) as client:
        turn = contextual_turn(agent, 'llm-path', ROUTER_LLM_Q)
    assert len(client.completions.calls) == 1, client.completions.calls
    assert turn.route == 'llm_answer', turn.route


def test_post_ticket_message_is_local(agent):
    """После создания заявки новое сообщение не уходит в LLM и не дублирует заявку."""
    baseline = len(escalation.list_tickets())
    _tv_dialogue_to_offer(agent, 'after-ticket')
    with _with_client(agent, _boom) as client:
        created = contextual_turn(agent, 'after-ticket', 'да')
        calls_before = len(client.completions.calls)
        follow = contextual_turn(agent, 'after-ticket', 'Проблемы с ТВ-приставкой')
    assert created.escalated and created.ticket
    assert follow.route == 'local_ticket', follow.route
    assert created.ticket['id'] in follow.reply
    assert 'новое обращение' in follow.reply.lower()
    # Раньше здесь был ответ модели «Заявка оформлена. Ожидайте уточнений».
    assert 'ожидайте уточнений' not in follow.reply.lower()
    assert len(client.completions.calls) == calls_before == 0
    assert len(escalation.list_tickets()) == baseline + 1


def test_new_conversation_isolated_from_previous(agent):
    """Новое обращение (новый session_id) не смешивается с предыдущей заявкой."""
    baseline = len(escalation.list_tickets())
    _tv_dialogue_to_offer(agent, 'iso-old')
    with _with_client(agent, _boom):
        created = contextual_turn(agent, 'iso-old', 'да')
        fresh = contextual_turn(agent, 'iso-new', 'Проблемы с ТВ-приставкой')
    assert created.escalated and created.ticket
    assert not fresh.escalated
    assert created.ticket['id'] not in fresh.reply
    assert fresh.reply != created.reply
    assert escalation.session_ticket('iso-new') is None
    assert escalation.session_ticket('iso-old')['id'] == created.ticket['id']
    assert len(escalation.list_tickets()) == baseline + 1


def test_sessions_are_isolated(agent):
    """История и заявки разных session_id не пересекаются."""
    baseline = len(escalation.list_tickets())
    with _with_client(agent, _boom):
        tv = contextual_turn(agent, 'iso-a', 'Проблемы с ТВ-приставкой')
        net = contextual_turn(agent, 'iso-b', 'На роутере горит красный LOS')
    assert tv.intent == 'tv_issue' and net.intent == 'tech_issue'
    assert 'los' in net.reply.lower()
    assert 'приставк' in tv.reply.lower() or 'hdmi' in tv.reply.lower()
    assert escalation.session_ticket('iso-a') is None
    assert escalation.session_ticket('iso-b') is None
    assert len(escalation.list_tickets()) == baseline
    assert all('los' not in (m['content'] or '').lower()
               for m in store.get_messages('iso-a'))


def test_llm_call_budget_for_typical_dialogue(agent):
    """Полный типовой ТВ-диалог с заявкой не тратит ни одного вызова OpenRouter."""
    _tv_dialogue_to_offer(agent, 'budget-tv')
    metrics = p.get_last_llm_metrics()
    assert metrics is not None
    assert metrics['calls'] == 0, metrics
    assert metrics['attempts'] == 0, metrics
    with _with_client(agent, _boom):
        created = contextual_turn(agent, 'budget-tv', 'да')
    assert created.escalated
    metrics = p.get_last_llm_metrics()
    assert metrics['calls'] == 0, metrics


def test_reported_tv_dialogue_sequence(agent):
    """Диалог ERT-000009: диагностика идёт по шагам, «нет» не отменяет заявку.

    Маршруты: три последовательных диагностических шага без повторов, затем
    предложение заявки, затем локальное создание по явной просьбе. Ни один
    ответ не уходит в OpenRouter.
    """
    baseline = len(escalation.list_tickets())
    sid = 'ert-000009'
    with _with_client(agent, _boom) as client:
        first = contextual_turn(agent, sid, 'Проблемы с ТВ-приставкой')
        second = contextual_turn(agent, sid, 'ничего не помогло, не работает')
        third = contextual_turn(agent, sid, 'нет')
        offer = contextual_turn(agent, sid, 'нет, не работает')
        created = contextual_turn(agent, sid, 'создайте заявку')
    assert len(client.completions.calls) == 0, 'диагностика не должна звать LLM'
    # Каждый следующий шаг отличается от предыдущего и не повторяет инструкцию.
    assert first.route == 'local_rag', first.route
    assert second.route == 'local_rag', second.route
    assert third.route == 'local_rag', third.route
    assert len({first.reply, second.reply, third.reply}) == 3
    # «нет, не работает» — это результат диагностики, а не отказ от заявки.
    assert offer.route == 'local_offer', offer.route
    assert offer.route != 'offer_declined'
    assert not offer.escalated
    # Явная просьба создаёт заявку локально.
    assert created.escalated and created.ticket
    assert created.ticket['intent'] == 'tv_issue'
    assert len(client.completions.calls) == 0, 'создание заявки не должно звать LLM'
    assert len(escalation.list_tickets()) == baseline + 1


def test_bare_no_after_offer_is_not_decline(agent):
    """Одиночное «нет» после предложения заявки не считается отказом."""
    _tv_dialogue_to_offer(agent, 'bare-no')
    with _with_client(agent, _boom):
        turn = contextual_turn(agent, 'bare-no', 'нет')
    assert turn.route != 'offer_declined', turn.route
    assert not turn.escalated


def test_negative_result_after_offer_is_not_decline(agent):
    """«не работает» после предложения заявки — результат диагностики, не отказ."""
    _tv_dialogue_to_offer(agent, 'neg-result')
    with _with_client(agent, _boom):
        turn = contextual_turn(agent, 'neg-result', 'не работает')
    assert turn.route != 'offer_declined', turn.route
    assert not turn.escalated


def test_explicit_ticket_decline_cancels_offer(agent):
    """«нет, заявку не надо» — явный отказ от заявки, заявка не создаётся."""
    baseline = len(escalation.list_tickets())
    _tv_dialogue_to_offer(agent, 'decline-explicit')
    with _with_client(agent, _boom):
        declined = contextual_turn(agent, 'decline-explicit', 'нет, заявку не надо')
        again = contextual_turn(agent, 'decline-explicit', 'не создавайте заявку')
    assert declined.route == 'offer_declined', declined.route
    assert not declined.escalated
    assert again.route == 'offer_declined', again.route
    assert not again.escalated
    assert len(escalation.list_tickets()) == baseline


# --------------------------------------------------------------------------- #
# ERT-000010: необъяснимое списание и бессмысленные сообщения
# --------------------------------------------------------------------------- #

def test_reported_billing_dialogue(agent):
    """ERT-000010: жалоба на списание понимается, вопросы не повторяются."""
    sid = 'ert-000010'

    def behaviour(kw):
        return _completion(_answer_json(
            reply='Когда произошло списание? Укажите примерную дату.',
            action='answer', category='billing', sources=('KB-004',)))

    with _with_client(agent, behaviour) as client:
        first = contextual_turn(agent, sid, 'Оплата, списания и тарифы')
        second = contextual_turn(agent, sid,
                                 'просто так списали 500р хотя я ничего не покупал')
        calls_after_complaint = len(client.completions.calls)
        third = contextual_turn(agent, sid, 'списание')
        fourth = contextual_turn(agent, sid, 'списание')
    # Первый ответ — не шаблон про скидку/подписку.
    assert 'скидк' not in first.reply.lower()
    assert 'подписк' not in first.reply.lower()
    # Свободная жалоба уходит в LLM.
    assert calls_after_complaint == 1, client.completions.calls
    assert second.route == 'llm_answer', second.route
    # Повтор ответа пользователя не приводит к повтору вопроса.
    assert third.reply != second.reply
    assert fourth.reply != third.reply
    assert len(client.completions.calls) == 1, 'простые уточнения не должны звать LLM'


def test_free_form_billing_understood_by_llm(agent):
    """Свободная формулировка проблемы уходит в LLM, а не в шаблон."""
    def behaviour(kw):
        return _completion(_answer_json(
            reply='Похоже, речь о необъяснимом списании. Когда оно произошло?',
            action='answer', category='billing', sources=('KB-004',)))

    with _with_client(agent, behaviour) as client:
        turn = contextual_turn(agent, 'free-billing',
                               'просто так списали 500р хотя я ничего не покупал')
    assert len(client.completions.calls) == 1
    assert turn.route == 'llm_answer', turn.route
    assert 'списан' in turn.reply.lower()
    assert 'скидк' not in turn.reply.lower()


def test_meaningless_message_asks_to_rephrase(agent):
    """Случайный набор символов не повторяет шаблон и не зовёт LLM."""
    sid = 'meaningless'
    with _with_client(agent, _boom) as client:
        contextual_turn(agent, sid, 'просто так списали 500р хотя я ничего не покупал')
        calls_before = len(client.completions.calls)
        junk = contextual_turn(agent, sid, 'asdfghjkl')
    assert junk.route == 'local_clarify', junk.route
    assert 'переформулир' in junk.reply.lower()
    assert len(client.completions.calls) == calls_before, \
        'бессмысленное сообщение не должно звать LLM'
    # Контекст сохранён: следующий осмысленный вопрос продолжает billing.
    with _with_client(agent, _boom):
        follow = contextual_turn(agent, sid, 'списание было вчера')
    assert follow.intent == 'billing', follow.intent


def test_ticket_description_ignores_meaningless(agent):
    """Бессмысленный текст не попадает в описание заявки."""
    baseline = len(escalation.list_tickets())
    sid = 'clean-desc'
    with _with_client(agent, _boom):
        contextual_turn(agent, sid, 'просто так списали 500р хотя я ничего не покупал')
        contextual_turn(agent, sid, 'asdfghjkl')
        created = contextual_turn(agent, sid, 'Оформите заявку.')
    assert created.escalated and created.ticket
    reason = created.ticket['reason'].lower()
    assert 'asdfghjkl' not in reason
    assert 'списали' in reason
    assert len(escalation.list_tickets()) == baseline + 1


def test_local_ticket_creation_uses_no_llm(agent):
    """Обычное локальное создание заявки не обращается к LLM."""
    baseline = len(escalation.list_tickets())
    with _with_client(agent, _boom) as client:
        turn = contextual_turn(agent, 'local-create', 'Оформите заявку на выезд инженера.')
    assert turn.escalated and turn.ticket
    assert len(client.completions.calls) == 0
    assert len(escalation.list_tickets()) == baseline + 1


def test_tv_scenario_preserved(agent):
    """Ранее исправленный ТВ-сценарий остаётся локальным и пошаговым."""
    with _with_client(agent, _boom) as client:
        first = contextual_turn(agent, 'tv-preserved', 'Проблемы с ТВ-приставкой')
        second = contextual_turn(agent, 'tv-preserved', 'не горит')
    assert len(client.completions.calls) == 0
    assert first.route == 'local_rag' and 'hdmi' in first.reply.lower()
    assert second.reply != first.reply


# --------------------------------------------------------------------------- #
# Таймауты, бюджет попыток и защита ключа
# --------------------------------------------------------------------------- #

def test_timeout_is_transient_and_falls_back(agent):
    """Таймаут SDK повторяется один раз, затем чат уходит в локальный RAG."""
    class APITimeoutError(RuntimeError):
        """Имя класса совпадает с таймаутом OpenAI SDK."""

    calls = {'n': 0}

    def behaviour(kw):
        calls['n'] += 1
        raise APITimeoutError('Request timed out.')

    with _with_client(agent, behaviour):
        turn = contextual_turn(agent, 'timeout-fallback', ROUTER_LLM_Q)
    assert calls['n'] == 2, calls['n']
    assert turn.route.startswith('fallback'), turn.route
    assert 'парол' in turn.reply.lower()
    assert 'timeout' not in turn.reply.lower()


def test_llm_attempt_budget_caps_requests(agent):
    """Бюджет попыток на ход ограничивает число HTTP-запросов к OpenRouter."""
    original_budget = config.MAX_LLM_CALLS_PER_TURN
    config.MAX_LLM_CALLS_PER_TURN = 2
    calls = {'n': 0}

    class HttpError(RuntimeError):
        status_code = 500

    def behaviour(kw):
        calls['n'] += 1
        raise HttpError('Internal Server Error')

    try:
        p.start_llm_metrics()
        with _with_client(agent, behaviour):
            try:
                agent.chat_json([{'role': 'user', 'content': 'x'}])
            except Exception:
                pass
            else:
                raise AssertionError('ожидалось исключение')
        metrics = p.get_llm_metrics()
    finally:
        config.MAX_LLM_CALLS_PER_TURN = original_budget
        p.reset_llm_metrics()
    assert calls['n'] == 2, calls['n']
    assert metrics['attempts'] == 2, metrics


def test_api_key_not_exposed(agent):
    """Ключ не попадает в ответы API, /health, виджет и HTML-страницы."""
    sentinel = 'sk-or-v1-TESTKEY0000000000000000000000000000000000000000000000000000'
    original_key = config.OPENROUTER_API_KEY
    config.OPENROUTER_API_KEY = sentinel
    try:
        from src import api
        health = api.health().body.decode('utf-8')
        assert sentinel not in health
        assert 'api_key_configured' in health
        with _with_client(agent, _boom):
            turn = contextual_turn(agent, 'key-leak', ROUTER_LLM_Q)
        assert sentinel not in turn.reply
        assert sentinel not in json.dumps(turn.citations, ensure_ascii=False)
    finally:
        config.OPENROUTER_API_KEY = original_key
        p.reset_agent()
    root = Path(__file__).resolve().parents[1]
    for name in ('widget/widget.js', 'widget/demo.html', 'admin/admin.html'):
        text = (root / name).read_text(encoding='utf-8')
        assert 'sk-or-' not in text, name
        assert 'OPENROUTER_API_KEY' not in text, name


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

def run():
    with TemporaryDirectory() as tmp:
        original_key = config.OPENROUTER_API_KEY
        original_backoff = config.OPENROUTER_RETRY_BACKOFF
        config.DB_PATH = Path(tmp) / 'pipeline_test.db'
        config.OPENROUTER_API_KEY = ''
        config.OPENROUTER_RETRY_BACKOFF = 0
        config.SUPPORT_WEBHOOK_URL = ''
        p.reset_agent()
        db.init_db()
        agent = p.TelecomAgent()
        try:
            check_categories(agent)
            check_filtered_retrieval(agent)
            test_only_retrieved_documents_sent(agent)
            test_fallback_when_openrouter_unavailable(agent)
            test_fallback_on_invalid_json(agent)
            test_fallback_on_empty_answer(agent)
            test_retry_without_response_format(agent)
            test_generic_400_retries_without_json_mode(agent)
            test_400_model_not_found_is_not_json_mode(agent)
            test_consent_after_offer_creates_ticket(agent)
            test_http_error_and_json_parsing(agent)
            test_retry_policy(agent)
            test_retry_on_rate_limit(agent)
            test_no_retry_when_free_models_unavailable(agent)
            test_list_content_parts_are_parsed(agent)
            test_content_parts_as_plain_strings(agent)
            test_reasoning_parts_are_ignored(agent)
            test_reasoning_only_content_raises_descriptive_error(agent)
            test_refusal_content_raises_descriptive_error(agent)
            test_empty_completion_retries_with_more_tokens(agent)
            test_parse_json_with_trailing_text(agent)
            test_describe_error_includes_message(agent)
            test_dialogue_remembers_speed(agent)
            test_llm_repeated_question_is_guarded(agent)
            test_known_facts_sent_to_llm(agent)
            test_dialogue_offers_ticket_and_creates(agent)
            test_ticket_appears_in_admin_list(agent)
            test_no_duplicate_ticket_and_status_offline(agent)
            test_explicit_request_creates_single_ticket_offline(agent)
            test_out_of_scope_without_model(agent)
            test_tv_consent_creates_ticket_with_context(agent)
            test_negative_consent_cancels_offer(agent)
            test_consent_without_category_asks_only_missing_field(agent)
            test_repeated_consent_does_not_duplicate(agent)
            test_consent_uses_no_llm(agent)
            test_tv_offer_from_llm_then_consent(agent)
            test_clear_message_uses_no_llm(agent)
            test_classification_does_not_retry_on_length(agent)
            test_llm_metrics_recorded(agent)
            test_tv_context_is_preserved(agent)
            test_local_dialogue_never_repeats_question(agent)
            test_tv_typical_dialogue_uses_no_llm(agent)
            test_offer_after_failures_is_local(agent)
            test_nonstandard_question_reaches_llm(agent)
            test_post_ticket_message_is_local(agent)
            test_new_conversation_isolated_from_previous(agent)
            test_sessions_are_isolated(agent)
            test_llm_call_budget_for_typical_dialogue(agent)
            test_reported_tv_dialogue_sequence(agent)
            test_bare_no_after_offer_is_not_decline(agent)
            test_negative_result_after_offer_is_not_decline(agent)
            test_explicit_ticket_decline_cancels_offer(agent)
            test_reported_billing_dialogue(agent)
            test_free_form_billing_understood_by_llm(agent)
            test_meaningless_message_asks_to_rephrase(agent)
            test_ticket_description_ignores_meaningless(agent)
            test_local_ticket_creation_uses_no_llm(agent)
            test_tv_scenario_preserved(agent)
            test_timeout_is_transient_and_falls_back(agent)
            test_llm_attempt_budget_caps_requests(agent)
            test_api_key_not_exposed(agent)
        finally:
            agent.client = None
            config.OPENROUTER_API_KEY = original_key
            config.OPENROUTER_RETRY_BACKOFF = original_backoff
        print('PIPELINE TEST: PASS')


if __name__ == '__main__':
    run()
