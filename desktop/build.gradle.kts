plugins {
    alias(libs.plugins.kotlin.jvm)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.compose)
}

kotlin {
    jvmToolchain(17)
}

dependencies {
    implementation(project(":core"))
    implementation(libs.compose.ui)
    implementation(libs.compose.foundation)
    implementation(libs.serialization.json)
    // Java Sound plugins: AudioSystem finds them on the classpath.
    runtimeOnly(libs.mp3spi)
    runtimeOnly(libs.jflac)
    testImplementation(kotlin("test"))
}

compose.desktop {
    application {
        mainClass = "symphora.desktop.MainKt"
        // Annotations and recordings live in the repository, wherever Gradle starts the app.
        jvmArgs("-Dsymphora.folder=${rootDir.path}", "-Xmx3g")
    }
}

tasks.register<JavaExec>("accompany") {
    group = "application"
    description = "Opens the accompanist: an orchestra that follows a soloist."
    mainClass = "symphora.desktop.accompanist.MainKt"
    classpath = sourceSets.main.get().runtimeClasspath
    javaLauncher = javaToolchains.launcherFor(java.toolchain)
    jvmArgs("-Dsymphora.folder=${rootDir.path}", "-Xmx3g")
}

tasks.test {
    useJUnitPlatform()
}
