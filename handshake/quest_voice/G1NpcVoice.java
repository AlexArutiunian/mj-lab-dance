package com.oculus.xrsamples.xrbodyfaceeyesocial;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.media.AudioAttributes;
import android.media.AudioManager;
import android.media.AudioFocusRequest;
import android.content.Context;
import android.util.Log;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.AudioTrack;
import android.media.MediaRecorder;
import android.media.audiofx.AcousticEchoCanceler;
import android.media.audiofx.NoiseSuppressor;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.concurrent.Future;
import android.util.Base64;
import org.json.JSONObject;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.File;
import java.io.FileInputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/** Local laptop transport only. No project API key or cloud endpoint in the APK. */
public final class G1NpcVoice {
    private volatile String voiceBase = null, deviceToken = "";
    private volatile String processingServer = "удалённый сервер";
    private long configModified = -1;
    private static final int RATE = 16000, MAX_SAMPLES = RATE * 30;
    public static final int MICROPHONE_PERMISSION = 703;
    private final Activity activity;
    private final ExecutorService work = Executors.newSingleThreadExecutor();
    private final ExecutorService control = Executors.newSingleThreadExecutor();
    private final ScheduledExecutorService poll = Executors.newSingleThreadScheduledExecutor();
    private final AtomicInteger epoch = new AtomicInteger();
    private final Object audioLock = new Object();
    private volatile String session = "", focused = "", mode = "local", status = "NPC: connecting", subtitle = "";
    private volatile boolean recording, sendNow, busy, closed, cloudAvailable;
    private volatile long echoTailUntil;
    private volatile boolean awaitingGreeting, greetingRequested;
    private final G1GazeTalkGate gazeTalk = new G1GazeTalkGate();
    private AcousticEchoCanceler echoCanceler;
    private NoiseSuppressor noiseSuppressor;
    private G1VoiceEchoGuard echoGuard;
    private int speakerRate;
    private volatile HttpURLConnection pending;
    private AudioRecord microphone;
    private AudioTrack speaker;
    private AudioFocusRequest speechFocus;
    private volatile int responseGeneration;
    private volatile long statusUntil;
    private static final class NpcRequestError extends Exception {
        NpcRequestError(String message) { super(message); }
    }

    private void failure(Exception error, String fallback) {
        status = error instanceof NpcRequestError ? error.getMessage() : fallback;
        statusUntil = android.os.SystemClock.elapsedRealtime()+8000;
        Log.w("G1NpcVoice", "voice failure: " + error.getClass().getSimpleName());
    }

    public G1NpcVoice(Activity activity) {
        this.activity = activity;
        poll.scheduleWithFixedDelay(this::refresh, 0, 500, TimeUnit.MILLISECONDS);
    }

    public String status() {
        String text = status + (subtitle.isEmpty() ? "" : "\n" + subtitle);
        return text.length() > 240 ? text.substring(0, 240) : text;
    }

    public void action(String name) {
        if (closed) return;
        Log.i("G1NpcVoice", "action=" + name);
        if ("end".equals(name)) { end(); return; }
        if ("mode".equals(name)) {
            if (!session.isEmpty() || busy) { status = "END TALK before changing brain"; return; }
            if (!cloudAvailable) { status = "API unavailable; local brain selected"; mode = "local"; return; }
            mode = "local".equals(mode) ? "cloud" : "local";
            status = "cloud".equals(mode) ? "API TEXT selected - paid; voice stays local" : "LOCAL brain selected";
            return;
        }
        if ("talk".equals(name)) {
            if (!session.isEmpty() || busy) return;
            if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                status = "Разрешите микрофон, затем нажмите TALK";
                activity.runOnUiThread(() -> activity.requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, MICROPHONE_PERMISSION));
                return;
            }
            final int generation = epoch.get();
            final String npc = focused;
            if (npc.isEmpty()) { status = "Look at a nearby NPC for 1 second"; return; }
            busy = true;
            status = "Взгляд на NPC — начинаю разговор";
            work.execute(() -> {
                try {
                    JSONObject body = new JSONObject().put("npc", npc).put("mode", mode).put("require_world", true).put("speak_greeting", true).put("stop_before_talk", true);
                    JSONObject result = json("/api/talk", body, false);
                    String token = result.getString("session");
                    if (generation != epoch.get() || closed) {
                        json("/api/end", new JSONObject().put("session", token), false);
                        return;
                    }
                    session = token;
                    if (result.optBoolean("pending")) {
                        awaitingGreeting = true; greetingRequested = false;
                        status = "NPC завершает движение; микрофон пока выключен";
                    } else acceptGreeting(result,token,generation);
                } catch (Exception error) {
                    if (generation == epoch.get()) failure(error,"Нет Wi-Fi связи с NPC-сервером ноутбука. Проверьте сеть Quest и ноутбука.");
                } finally { if (generation == epoch.get()) busy = false; }
            });
            return;
        }
        if ("record".equals(name)) {
            if (session.isEmpty()) { status = "Сначала выберите NPC и нажмите TALK"; return; }
            sendNow = true;
        }
    }

    private void refresh() {
        if (closed) return;
        try {
            loadPairing();
            String observedSession = session;
            JSONObject state = json("/api/state", null, false);
            JSONObject world = state.optJSONObject("world");
            focused = world != null && world.optBoolean("connected") ? world.optString("focus", "") : "";
            if ("null".equals(focused)) focused = "";
            cloudAvailable = state.optBoolean("cloud_available");
            if (!observedSession.isEmpty() && observedSession.equals(session) && state.optBoolean("own_session") && !recording && !awaitingGreeting)
                startListening(observedSession);
            if (!observedSession.isEmpty() && observedSession.equals(session) && !state.optBoolean("own_session")) {
                end();
                status = "Conversation closed - focus NPC and TALK";
            } else if (!observedSession.isEmpty() && observedSession.equals(session) && awaitingGreeting && !state.optBoolean("waiting") && !greetingRequested) {
                greetingRequested = true; busy = true;
                final String token = observedSession;
                final int generation = epoch.get();
                work.execute(() -> {
                    try {
                        JSONObject greeting=json("/api/greeting",new JSONObject().put("session",token),true);
                        if (generation == epoch.get() && token.equals(session) && !closed) acceptGreeting(greeting,token,generation);
                    } catch (Exception error) {
                        if (generation == epoch.get()) { end(); failure(error,"Не удалось начать разговор после остановки NPC"); }
                    } finally { if (generation == epoch.get()) busy = false; }
                });
            } else if (session.isEmpty() && !busy && android.os.SystemClock.elapsedRealtime() >= statusUntil) {
                JSONObject personas = state.optJSONObject("personas");
                JSONObject person = personas == null ? null : personas.optJSONObject(focused);
                String label = person == null ? focused : person.optString("name", focused);
                status = world == null || !world.optBoolean("connected") ? "NPC: нет свежих данных мира. Мир на паузе или загружается." : focused.isEmpty() ?
                    "Посмотрите на NPC около секунды — разговор начнётся сам" : "Выбран: " + label + " — разговор по взгляду (" + ("cloud".equals(mode) ? "API PAID" : "LOCAL") + ")";
            }
            if (gazeTalk.update(focused,android.os.SystemClock.elapsedRealtime(),session.isEmpty() && !busy)) action("talk");
        } catch (Exception error) {
            if (!session.isEmpty()) end();
            if (android.os.SystemClock.elapsedRealtime() >= statusUntil) failure(error,"Нет Wi-Fi голосовой связи с ноутбуком. Проверьте общую сеть и NPC voice LAN server.");
        }
    }

    private void acceptGreeting(JSONObject result,String token,int generation) throws Exception {
        awaitingGreeting=false;
        startListening(token);
        subtitle=result.optString("greeting");
        status="MIC ON — говорите; пауза 3 с отправляет реплику";
        if (result.has("audio") && !result.isNull("audio")) {
            responseGeneration=result.getInt("generation");
            status="MIC ON — NPC говорит; можно перебить голосом";
            play(Base64.decode(result.getString("audio"),Base64.DEFAULT),generation,token,responseGeneration);
        }
    }

    private void startListening(String token) throws Exception {
        final AudioRecord source;
        synchronized (audioLock) {
            if (microphone != null || closed || !token.equals(session)) return;
            int size = Math.max(4096, AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT));
            source = new AudioRecord(MediaRecorder.AudioSource.VOICE_COMMUNICATION, RATE,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, size * 2);
            try {
                if (source.getState() != AudioRecord.STATE_INITIALIZED) throw new IllegalStateException("Microphone unavailable");
                if (AcousticEchoCanceler.isAvailable()) {
                    echoCanceler = AcousticEchoCanceler.create(source.getAudioSessionId());
                    if (echoCanceler != null) echoCanceler.setEnabled(true);
                }
                if (NoiseSuppressor.isAvailable()) {
                    noiseSuppressor = NoiseSuppressor.create(source.getAudioSessionId());
                    if (noiseSuppressor != null) noiseSuppressor.setEnabled(true);
                }
                source.startRecording();
                if (source.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) throw new IllegalStateException("Microphone start failed");
                microphone = source; recording = true; sendNow = false;
                Log.i("G1NpcVoice", "MIC ON auto silence_ms=3000 aec=" + (echoCanceler != null && echoCanceler.getEnabled()));
            } catch (Exception error) { source.release(); releaseEffects(); throw error; }
        }
        new Thread(() -> capture(source, token), "g1-npc-listen").start();
    }

    private void capture(AudioRecord source, String token) {
        G1VoiceTurnDetector gate = new G1VoiceTurnDetector();
        ByteArrayOutputStream pcm = new ByteArrayOutputStream(MAX_SAMPLES * 2);
        ArrayDeque<byte[]> pre = new ArrayDeque<>();
        int preBytes = 0, generation = epoch.get();
        Future<Integer> interrupted = null;
        byte[] block = new byte[640]; // 20 ms, PCM16 mono16k.
        try {
            while (recording && token.equals(session) && !closed) {
                int count = source.read(block, 0, block.length, AudioRecord.READ_BLOCKING);
                if (count < 0) throw new IllegalStateException("Microphone read failed");
                if (count == 0) continue;
                boolean playing, echo = false;
                synchronized (audioLock) {
                    playing = speaker != null;
                    if (playing && echoGuard != null) {
                        long head = Integer.toUnsignedLong(speaker.getPlaybackHeadPosition()) * RATE / speakerRate;
                        echo = echoGuard.matches(block, count, head);
                    }
                }
                boolean active = gate.active();
                if (!active && android.os.SystemClock.elapsedRealtime() < echoTailUntil) echo = true;
                if (!active) {
                    if (echo) { pre.clear(); preBytes = 0; }
                    else {
                        pre.add(Arrays.copyOf(block, count)); preBytes += count;
                        while (preBytes > RATE * 2 / 2 && !pre.isEmpty()) preBytes -= pre.removeFirst().length;
                    }
                }
                int event = gate.accept(G1VoiceTurnDetector.rms(block, count), count * 1000 / (RATE * 2), playing, echo);
                if (event == G1VoiceTurnDetector.START) {
                    generation = epoch.incrementAndGet();
                    HttpURLConnection old = pending;
                    if (old != null) old.disconnect();
                    stopPlayback();
                    busy = false;
                    interrupted = control.submit(() -> {
                        try { return json("/api/interrupt", new JSONObject().put("session", token).put("capturing", true), false).getInt("generation"); }
                        catch (Exception error) { throw new RuntimeException(error); }
                    });
                    pcm.reset();
                    for (byte[] part : pre) pcm.write(part, 0, part.length);
                    pre.clear(); preBytes = 0;
                    status = "MIC ON — слушаю; пауза 3 с отправляет реплику";
                    Log.i("G1NpcVoice", "speech_start interrupted=" + playing);
                } else if (active) pcm.write(block, 0, count);
                boolean forced = sendNow; sendNow = false;
                if (event == G1VoiceTurnDetector.FINISH || (forced && gate.active())) {
                    gate.reset();
                    byte[] audio = pcm.toByteArray(); pcm.reset(); pre.clear(); preBytes = 0;
                    // Keep a short tail; avoid sending three seconds of endpoint silence.
                    if (event == G1VoiceTurnDetector.FINISH && audio.length < MAX_SAMPLES * 2 - 16000)
                        audio = Arrays.copyOf(audio, Math.max(RATE/5, audio.length - RATE*2*27/10));
                    if (audio.length < RATE/5) continue;
                    final byte[] wav = wav(audio);
                    final int turn = generation;
                    final Future<Integer> fence = interrupted;
                    busy = true;
                    status = "MIC ON — NPC думает; говорите, чтобы перебить";
                    Log.i("G1NpcVoice", "speech_submit bytes=" + audio.length);
                    work.execute(() -> {
                        try {
                            int expected = fence == null ? -1 : fence.get(5, TimeUnit.SECONDS);
                            if (turn == epoch.get() && token.equals(session) && !closed) sendAudio(wav, token, turn, expected);
                        } catch (Exception error) {
                            if (turn == epoch.get()) { busy = false; failure(error, "Реплика не отправлена; повторите или нажмите END"); }
                        }
                    });
                }
            }
        } catch (Exception error) {
            if (token.equals(session) && !closed) { end(); failure(error, "Микрофон остановлен; нажмите TALK заново"); }
        } finally {
            synchronized (audioLock) {
                try { source.stop(); } catch (Exception ignored) { }
                source.release();
                if (microphone == source) { microphone = null; recording = false; releaseEffects(); }
            }
            Log.i("G1NpcVoice", "MIC OFF");
        }
    }

    private void releaseEffects() {
        if (echoCanceler != null) { echoCanceler.release(); echoCanceler = null; }
        if (noiseSuppressor != null) { noiseSuppressor.release(); noiseSuppressor = null; }
    }

    private void stopRecording(boolean ignored) {
        synchronized (audioLock) {
            recording = false; sendNow = false;
            if (microphone != null) {
                try { microphone.stop(); } catch (Exception error) { }
            }
        }
    }

    private void sendAudio(byte[] wav, String token, int generation, int expected) {
        try {
            JSONObject result = request("/api/audio", wav, token, true, expected);
            if (generation != epoch.get() || !token.equals(session) || closed) return;
            subtitle = result.optString("answer");
            Log.i("G1NpcVoice", "reply audio=" + !result.isNull("audio"));
            responseGeneration = result.getInt("generation");
            status = result.isNull("audio") ? "MIC ON — ответ текстом, озвучка недоступна" : "MIC ON — NPC говорит; можно перебить голосом";
            if (!result.isNull("audio")) play(Base64.decode(result.getString("audio"), Base64.DEFAULT), generation, token, responseGeneration);
        } catch (Exception error) {
            if (generation == epoch.get()) failure(error,"Ошибка передачи голоса. Нажмите END и повторите TALK.");
        } finally { if (generation == epoch.get()) busy = false; }
    }

    private void play(byte[] wav, int generation, String token, int response) throws Exception {
        ByteBuffer data = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN);
        if (wav.length < 44 || data.getInt(0) != 0x46464952 || data.getInt(8) != 0x45564157) throw new IllegalArgumentException();
        int channels = 0, rate = 0, offset = 0, count = 0;
        for (int i = 12; i + 8 <= wav.length;) {
            int kind = data.getInt(i), length = data.getInt(i + 4);
            if (length < 0 || length > wav.length - i - 8) throw new IllegalArgumentException();
            if (kind == 0x20746d66 && length >= 16) {
                if (data.getShort(i + 8) != 1 || data.getShort(i + 22) != 16) throw new IllegalArgumentException();
                channels = data.getShort(i + 10); rate = data.getInt(i + 12);
            }
            if (kind == 0x61746164) { offset = i + 8; count = length; }
            i += 8 + length + (length & 1);
        }
        if ((channels != 1 && channels != 2) || rate < 8000 || rate > 96000 || count < 2 || count > rate * channels * 2 * 30) throw new IllegalArgumentException();
        final AudioTrack track;
        synchronized (audioLock) {
            if (generation != epoch.get() || closed) return;
            track = new AudioTrack.Builder().setAudioAttributes(new AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_GAME).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                .setAudioFormat(new AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT).setSampleRate(rate)
                    .setChannelMask(channels == 1 ? AudioFormat.CHANNEL_OUT_MONO : AudioFormat.CHANNEL_OUT_STEREO).build())
                .setBufferSizeInBytes(count).setTransferMode(AudioTrack.MODE_STATIC).build();
            AudioManager manager = (AudioManager) activity.getSystemService(Context.AUDIO_SERVICE);
            speechFocus = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
                .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                .setOnAudioFocusChangeListener(change -> {}).build();
            int focusResult = manager.requestAudioFocus(speechFocus);
            speaker = track;
            speakerRate = rate;
            echoGuard = new G1VoiceEchoGuard(wav, offset, count, channels, rate);
            Log.i("G1NpcVoice", "play rate=" + rate + " bytes=" + count + " focus=" + focusResult);
            if (track.write(wav, offset, count) != count) throw new IllegalStateException();
            track.play();
        }
        playback(token, response, true);
        final int frames = count / channels / 2;
        new Thread(() -> {
            long deadline = android.os.SystemClock.elapsedRealtime() + 32000;
            try {
                while (generation == epoch.get() && !closed && android.os.SystemClock.elapsedRealtime() < deadline) {
                    synchronized (audioLock) {
                        if (speaker != track || track.getPlaybackHeadPosition() >= frames) break;
                    }
                    Thread.sleep(30);
                }
            } catch (Exception ignored) { }
            finally {
                synchronized (audioLock) {
                    if (speaker == track) { track.release(); speaker = null; echoGuard = null; echoTailUntil = android.os.SystemClock.elapsedRealtime()+350; abandonSpeechFocus(); }
                }
                if (generation == epoch.get()) {
                    playback(token, response, false);
                    status = "MIC ON — говорите; пауза 3 с отправляет реплику";
                }
            }
        }, "g1-npc-playback").start();
    }

    private void playback(String token, int generation, boolean playing) {
        if (closed) return;
        control.execute(() -> {
            try { json("/api/playback", new JSONObject().put("session", token).put("generation", generation).put("playing", playing), false); }
            catch (Exception ignored) { }
        });
    }

    private void stopPlayback() {
        synchronized (audioLock) {
            if (speaker != null) {
                try { speaker.pause(); speaker.flush(); } catch (Exception ignored) { }
                speaker.release(); speaker = null; echoGuard = null; echoTailUntil = android.os.SystemClock.elapsedRealtime()+350; abandonSpeechFocus();
            }
        }
    }

    private void abandonSpeechFocus() {
        if (speechFocus != null) {
            ((AudioManager) activity.getSystemService(Context.AUDIO_SERVICE)).abandonAudioFocusRequest(speechFocus);
            speechFocus = null;
        }
    }

    public void end() {
        epoch.incrementAndGet();
        String token = session;
        session = "";
        gazeTalk.block(focused);
        awaitingGreeting = false; greetingRequested = false;
        busy = false;
        mode = "local";
        stopRecording(false);
        stopPlayback();
        HttpURLConnection connection = pending;
        if (connection != null) connection.disconnect();
        subtitle = "";
        status = "NPC conversation ended; MIC OFF";
        if (!token.isEmpty() && !closed) control.execute(() -> {
            try { json("/api/end", new JSONObject().put("session", token), false); }
            catch (Exception ignored) { }
        });
    }

    public void close() {
        end(); closed = true;
        poll.shutdownNow(); work.shutdownNow(); control.shutdown();
    }

    private JSONObject json(String path, JSONObject body, boolean cancellable) throws Exception {
        return request(path, body == null ? null : body.toString().getBytes(StandardCharsets.UTF_8), null, cancellable);
    }

    private JSONObject request(String path, byte[] body, String token, boolean cancellable) throws Exception {
        return request(path, body, token, cancellable, -1);
    }

    private JSONObject request(String path, byte[] body, String token, boolean cancellable, int expected) throws Exception {
        String base = voiceBase, capability = deviceToken;
        if (base == null || capability.isEmpty()) throw new NpcRequestError("Не настроен Wi-Fi голос. Один раз запустите обновлённый sports.sh или run.sh с ноутбука для сопряжения.");
        HttpURLConnection connection = (HttpURLConnection) new URL(base + path).openConnection();
        if (cancellable) pending = connection;
        connection.setConnectTimeout(2000); connection.setReadTimeout(("/api/audio".equals(path) || "/api/talk".equals(path) || "/api/greeting".equals(path)) ? 120000 : 3000);
        connection.setUseCaches(false);
        connection.setRequestProperty("Origin", base);
        connection.setRequestProperty("X-G1-Voice-Token", capability);
        try {
            if (body != null) {
                connection.setRequestMethod("POST"); connection.setDoOutput(true);
                connection.setFixedLengthStreamingMode(body.length);
                connection.setRequestProperty("Content-Type", token == null ? "application/json" : "audio/wav");
                if (token != null) { connection.setRequestProperty("X-Session", token); connection.setRequestProperty("X-Audio-Format", "wav");
                    if (expected >= 0) connection.setRequestProperty("X-Reply-Generation", Integer.toString(expected)); }
                try (java.io.OutputStream output = connection.getOutputStream()) { output.write(body); }
            }
            int responseCode = connection.getResponseCode();
            if (responseCode != 200) {
                String message = "NPC запрос отклонён (" + responseCode + ")";
                InputStream errorStream = connection.getErrorStream();
                if (errorStream != null) {
                    try (InputStream input = errorStream; ByteArrayOutputStream output = new ByteArrayOutputStream()) {
                        byte[] buffer = new byte[512]; int n;
                        while (output.size()<4096 && (n=input.read(buffer,0,Math.min(buffer.length,4096-output.size())))>0) output.write(buffer,0,n);
                        message = new JSONObject(new String(output.toByteArray(),StandardCharsets.UTF_8)).optString("error",message);
                    } catch (Exception ignored) { }
                }
                if (message.length()>220) message=message.substring(0,220);
                throw new NpcRequestError(message);
            }
            try (InputStream input = connection.getInputStream(); ByteArrayOutputStream output = new ByteArrayOutputStream()) {
                byte[] buffer = new byte[8192]; int n;
                while ((n = input.read(buffer)) != -1) {
                    if (output.size() + n > 12 * 1024 * 1024) throw new IllegalStateException("NPC response bound");
                    output.write(buffer, 0, n);
                }
                return new JSONObject(new String(output.toByteArray(), StandardCharsets.UTF_8));
            }
        } finally {
            if (pending == connection) pending = null;
            connection.disconnect();
        }
    }

    private void loadPairing() throws Exception {
        File config = new File(activity.getFilesDir(), "npc_lan.json");
        if (!config.exists()) return;
        if (config.lastModified() == configModified && voiceBase != null) return;
        if (config.length() > 4096) throw new NpcRequestError("Некорректная конфигурация Wi-Fi голоса");
        byte[] raw = new byte[(int)config.length()];
        try (FileInputStream input = new FileInputStream(config)) {
            int offset=0,n;
            while (offset<raw.length && (n=input.read(raw,offset,raw.length-offset))>0) offset+=n;
            if (offset!=raw.length) return;
        }
        JSONObject data = new JSONObject(new String(raw,StandardCharsets.UTF_8));
        String host = data.getString("host"), capability = data.getString("token");
        int port = data.getInt("port");
        if (!host.matches("[0-9]+\\.[0-9]+\\.[0-9]+\\.[0-9]+")) throw new NpcRequestError("Для Wi-Fi голоса нужен локальный IPv4 ноутбука");
        String[] parts = host.split("\\.");
        int a=Integer.parseInt(parts[0]),b=Integer.parseInt(parts[1]);
        for (String part:parts) if (Integer.parseInt(part)>255) throw new NpcRequestError("Некорректный Wi-Fi адрес");
        if (!(a==10 || a==192&&b==168 || a==172&&b>=16&&b<=31) || port<1024 || port>65535 || !capability.matches("[A-Za-z0-9_-]{32,128}"))
            throw new NpcRequestError("Некорректное локальное сопряжение голоса");
        String endpoint = "http://"+host+":"+port;
        if (voiceBase != null && (!endpoint.equals(voiceBase) || !capability.equals(deviceToken))) end();
        deviceToken=capability;voiceBase=endpoint;configModified=config.lastModified();
        processingServer=data.optString("server","удалённый сервер");
        status="Wi-Fi голос подключён; обработка на "+processingServer;
    }

    private static byte[] wav(byte[] pcm) {
        ByteBuffer b = ByteBuffer.allocate(44 + pcm.length).order(ByteOrder.LITTLE_ENDIAN);
        b.putInt(0x46464952).putInt(36 + pcm.length).putInt(0x45564157);
        b.putInt(0x20746d66).putInt(16).putShort((short)1).putShort((short)1);
        b.putInt(RATE).putInt(RATE * 2).putShort((short)2).putShort((short)16);
        b.putInt(0x61746164).putInt(pcm.length).put(pcm);
        return b.array();
    }
}
