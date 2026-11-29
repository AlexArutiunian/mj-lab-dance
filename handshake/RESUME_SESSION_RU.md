# Продолжение: 29 ноября

Ветка experiment/g1-handshake-rl. Код и APK пережили перезагрузку; процессы нужно запустить заново.
Последний интерфейс: большой FPV снизу, коллаж сверху, отдельное меню паузы перед взглядом.
A: пауза/продолжение; X: NORMAL/CARRY; B: центр FPV.
Без контроллеров пауза и пункты меню выбираются удержанием взгляда 0.75 секунды; щипок не нужен.
Меню появляется только после заморозки физики. Перед продолжением задержка0.9сек.
Обычная походка NORMAL по умолчанию. Сцена начинает на паузе.

Готовый APK: handshake_runs/checkpoints/20261129-quest-menu/G1Teleop.apk.
SDK-патчи: handshake/native_quest_dashboard.patch и patches/quest_tinyui_pinch.patch (cpp+h).
Загрузка обоих обязательна; gaze_dwell.h и quest_* headers находятся в handshake/.

Проверено: сборка APK; standalone C++ тест dwell;19 Python тестов физики/режимов/камеры; переключения и побитная пауза MuJoCo без падений.
Не подтверждено: удобство последнего меню взглядом на шлеме; фактический захват/открытие двери/перенос предметов.
Последняя жалоба: рука к боковым кнопкам меняла позу робота. Новое меню взглядом предназначено устранить это, а не объявлено принятым пользователем.
Точное физическое состояние до выключения не выгружалось; после загрузки мир стартует заново. Записи/метрики в handshake_runs/, ассеты в ~/.cache/g1-world, вне Git.

2026-11-29: restored all six pipeline processes after reboot; D415 detected, FAB approximately29FPS, both Quest streams connected, performance profile restored. Added paused-menu repositioning after XR frame gap>0.5sec or head translation>0.45m, preventing a menu anchored where the headset lay during boot. APK built/installed. Native dwell regression test passed. Operator will test in the headset separately; do not request simultaneous chat replies or restart during that test.

### Сброс робота и мира

В меню паузы добавлены два отдельных действия. RESET ROBOT выбирается удержанием взгляда 1,2 секунды: робот встаёт в нейтральную позу в текущих координатах XY с сохранением направления. Положения и скорости предметов, а также время симуляции сохраняются. HARD RESET требует удержания взгляда 2 секунды и возвращает весь мир и робота в начальное состояние. После обоих действий симуляция остаётся на паузе; продолжение через RESUME.

Обновлённый APK установлен 29 ноября. Для загрузки новых команд физика однократно перезапущена с разрешения пользователя. PID нового процесса при запуске: 118841.
