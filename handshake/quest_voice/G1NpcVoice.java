package com.oculus.xrsamples.xrbodyfaceeyesocial;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.AudioTrack;
import android.media.MediaRecorder;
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
    private static final int RATE = 16000, MAX_SAMPLES = RATE * 15;
    public static final int MICROPHONE_PERMISSION = 703;
    private final Activity activity;
    private final ExecutorService work = Executors.newSingleThreadExecutor();
    private final ExecutorService control = Executors.newSingleThreadExecutor();
    private final ScheduledExecutorService poll = Executors.newSingleThreadScheduledExecutor();
    private final AtomicInteger epoch = new AtomicInteger();
    private final Object audioLock = new Object();
    private volatile String session = "", focused = "", mode = "local", status = "NPC: connecting", subtitle = "";
    private volatile boolean recording, submitRecording, busy, closed, cloudAvailable;
    private volatile HttpURLConnection pending;
    private AudioRecord microphone;
    private AudioTrack speaker;
    private volatile int responseGeneration;
    private volatile long statusUntil;
    private static final class NpcRequestError extends Exception {
        NpcRequestError(String message) { super(message); }
    }

    private void failure(Exception error, String fallback) {
        status = error instanceof NpcRequestError ? error.getMessage() : fallback;
        statusUntil = android.os.SystemClock.elapsedRealtime()+8000;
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
            final int generation = epoch.get();
            final String npc = focused;
            if (npc.isEmpty()) { status = "Look at a nearby NPC for 1 second"; return; }
            busy = true;
            status = "Opening NPC conversation";
            work.execute(() -> {
                try {
                    JSONObject body = new JSONObject().put("npc", npc).put("mode", mode).put("require_world", true);
                    JSONObject result = json("/api/talk", body, false);
                    String token = result.getString("session");
                    if (generation != epoch.get() || closed) {
                        json("/api/end", new JSONObject().put("session", token), false);
                        return;
                    }
                    session = token;
                    subtitle = result.optString("greeting");
                    status = "TALK готов — RECORD; " + mode.toUpperCase()+" @ "+processingServer;
                } catch (Exception error) {
                    if (generation == epoch.get()) failure(error,"Нет Wi-Fi связи с NPC-сервером ноутбука. Проверьте сеть Quest и ноутбука.");
                } finally { busy = false; }
            });
            return;
        }
        if ("record".equals(name)) {
            if (recording) { stopRecording(true); return; }
            if (session.isEmpty()) { status = "Select NPC, then press TALK first"; return; }
            if (busy) { status = "Waiting for answer; END cancels"; return; }
            if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                status = "Allow microphone, then press RECORD again";
                activity.runOnUiThread(() -> activity.requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, MICROPHONE_PERMISSION));
                return;
            }
            final int generation = epoch.incrementAndGet();
            stopPlayback();
            control.execute(() -> {
                try { json("/api/interrupt", new JSONObject().put("session", session), false); }
                catch (Exception ignored) { }
            });
            final String token = session;
            busy = true;
            work.execute(() -> {
                try { if (generation == epoch.get() && token.equals(session) && !closed) startRecording(generation, token); }
                finally { busy = false; }
            });
        }
    }

    private void refresh() {
        if (closed) return;
        try {
            loadPairing();
            JSONObject state = json("/api/state", null, false);
            JSONObject world = state.optJSONObject("world");
            focused = world != null && world.optBoolean("connected") ? world.optString("focus", "") : "";
            if ("null".equals(focused)) focused = "";
            cloudAvailable = state.optBoolean("cloud_available");
            if (!session.isEmpty() && !state.optBoolean("busy")) {
                end();
                status = "Conversation closed - focus NPC and TALK";
            } else if (session.isEmpty() && !busy && android.os.SystemClock.elapsedRealtime() >= statusUntil) {
                JSONObject personas = state.optJSONObject("personas");
                JSONObject person = personas == null ? null : personas.optJSONObject(focused);
                String label = person == null ? focused : person.optString("name", focused);
                status = world == null || !world.optBoolean("connected") ? "NPC: нет свежих данных мира. Мир на паузе или загружается." : focused.isEmpty() ?
                    "Посмотрите на NPC в игровом окне, не на другого игрока; затем NPC TALK" : "Выбран: " + label + " — TALK (" + ("cloud".equals(mode) ? "API PAID" : "LOCAL") + ")";
            }
        } catch (Exception error) {
            if (!session.isEmpty()) end();
            if (android.os.SystemClock.elapsedRealtime() >= statusUntil) failure(error,"Нет Wi-Fi голосовой связи с ноутбуком. Проверьте общую сеть и NPC voice LAN server.");
        }
    }

    private void startRecording(int generation, String token) {
        synchronized (audioLock) {
            if (microphone != null || closed) return;
            try {
                int size = Math.max(4096, AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT));
                microphone = new AudioRecord(MediaRecorder.AudioSource.VOICE_COMMUNICATION, RATE,
                    AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, size * 2);
                if (microphone.getState() != AudioRecord.STATE_INITIALIZED) throw new IllegalStateException();
                microphone.startRecording();
                if (microphone.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) throw new IllegalStateException();
                recording = true;
                submitRecording = false;
                status = "MIC ON - press RECORD / SEND again (max 15s)";
            } catch (Exception ignored) {
                if (microphone != null) microphone.release();
                microphone = null;
                status = "Microphone denied or unavailable";
                return;
            }
        }
        new Thread(() -> {
            ByteArrayOutputStream pcm = new ByteArrayOutputStream(MAX_SAMPLES * 2);
            byte[] block = new byte[2048];
            AudioRecord source;
            synchronized (audioLock) { source = microphone; }
            try {
                while (recording && generation == epoch.get() && pcm.size() < MAX_SAMPLES * 2) {
                    int count = source.read(block, 0, Math.min(block.length, MAX_SAMPLES * 2 - pcm.size()));
                    if (count < 0) break;
                    if (count > 0) pcm.write(block, 0, count);
                }
                if (pcm.size() >= MAX_SAMPLES * 2) submitRecording = true;
            } catch (Exception ignored) {
                submitRecording = false;
            } finally {
                synchronized (audioLock) {
                    try { source.stop(); } catch (Exception ignored) { }
                    source.release();
                    if (microphone == source) microphone = null;
                    recording = false;
                }
            }
            if (submitRecording && generation == epoch.get() && token.equals(session) && pcm.size() >= RATE / 5) {
                busy = true;
                status = "Thinking / local speech recognition";
                byte[] wav = wav(pcm.toByteArray());
                work.execute(() -> sendAudio(wav, token, generation));
            } else if (generation == epoch.get()) status = "TALK ready - recording discarded";
        }, "g1-npc-record").start();
    }

    private void stopRecording(boolean submit) {
        synchronized (audioLock) {
            submitRecording = submit;
            recording = false;
            if (microphone != null) {
                try { microphone.stop(); } catch (Exception ignored) { }
            }
        }
    }

    private void sendAudio(byte[] wav, String token, int generation) {
        try {
            JSONObject result = request("/api/audio", wav, token, true);
            if (generation != epoch.get() || !token.equals(session) || closed) return;
            subtitle = result.optString("answer");
            responseGeneration = result.getInt("generation");
            status = result.isNull("audio") ? "Text answer - TTS unavailable" : "NPC speaking - RECORD interrupts";
            if (!result.isNull("audio")) play(Base64.decode(result.getString("audio"), Base64.DEFAULT), generation, token, responseGeneration);
        } catch (Exception error) {
            if (generation == epoch.get()) failure(error,"Ошибка передачи голоса. Нажмите END и повторите TALK.");
        } finally { busy = false; }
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
            speaker = track;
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
                    if (speaker == track) { track.release(); speaker = null; }
                }
                if (generation == epoch.get()) {
                    playback(token, response, false);
                    status = "TALK ready - RECORD for next turn";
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
                speaker.release(); speaker = null;
            }
        }
    }

    public void end() {
        epoch.incrementAndGet();
        String token = session;
        session = "";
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
        String base = voiceBase, capability = deviceToken;
        if (base == null || capability.isEmpty()) throw new NpcRequestError("Не настроен Wi-Fi голос. Один раз запустите обновлённый sports.sh или run.sh с ноутбука для сопряжения.");
        HttpURLConnection connection = (HttpURLConnection) new URL(base + path).openConnection();
        if (cancellable) pending = connection;
        connection.setConnectTimeout(2000); connection.setReadTimeout("/api/audio".equals(path) ? 85000 : 3000);
        connection.setUseCaches(false);
        connection.setRequestProperty("Origin", base);
        connection.setRequestProperty("X-G1-Voice-Token", capability);
        try {
            if (body != null) {
                connection.setRequestMethod("POST"); connection.setDoOutput(true);
                connection.setFixedLengthStreamingMode(body.length);
                connection.setRequestProperty("Content-Type", token == null ? "application/json" : "audio/wav");
                if (token != null) { connection.setRequestProperty("X-Session", token); connection.setRequestProperty("X-Audio-Format", "wav"); }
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
